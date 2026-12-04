import json
import os
from pathlib import Path
import sys

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from csa_inputs import build
import csa_golden


@register('qsmla_csa_l2')
class CsaGuard(BaseApi):
    @torch.no_grad()
    def __call__(self, input_data, with_output=False):
        spec = self.task_result.case_config.strategy['csa']
        torch.set_num_threads(int(os.environ.get('CSA_CPU_THREADS', '4')))
        q, kwargs = build(spec)
        total = len(q)
        rows = spec['rows']
        high = self.device == 'cpu' and self.task_result.is_benchmark_task
        role = 'fp64' if high else self.device
        if self.device == 'npu':
            import torch_npu
            impl = Path(os.environ['QSMLA_IMPL']).resolve(strict=True)
            sys.path.insert(0, str(impl))
            import qsmla
            if Path(qsmla.__file__).resolve().parent != impl:
                raise RuntimeError('qsmla was imported from an unexpected release')
            dev = torch.device('npu', int(self.device_id))
            torch.npu.set_device(dev)
            torch.npu.set_compile_mode(jit_compile=False)
            kwargs = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in kwargs.items()}
            y, lse = qsmla.run(q.to(dev), **kwargs)
            torch.npu.synchronize(dev)
            if y.dtype != torch.bfloat16 or list(y.shape) != [total, 64, 512]:
                raise AssertionError('unexpected attention output signature')
            if lse.dtype != torch.float32 or list(lse.shape) != ([1, total, 64] if spec['lse'] else [0]):
                raise AssertionError('unexpected LSE signature')
            if rows is not None:
                idx = torch.tensor(rows, device=dev)
                y = y.index_select(0, idx)
                if spec['lse']:
                    lse = lse.index_select(1, idx)
            if os.environ.get('CSA_NEGATIVE_CONTROL') == '1':
                y = y + 1
        elif self.device == 'cpu':
            y, lse = csa_golden.run(q, **kwargs, rows=rows, fp64=high)
        else:
            raise ValueError(f'unsupported ATK backend {self.device}')
        outputs = (y, lse) if spec['lse'] else (y,)
        if any(not torch.isfinite(x).all().item() for x in outputs):
            raise AssertionError(f"non-finite output in {spec['name']} ({role})")
        if spec['name'] == 'empty-visible' and any(x.count_nonzero().item() for x in outputs):
            raise AssertionError('empty visible set must return zero')
        audit = os.environ.get('CSA_AUDIT_DIR')
        if audit:
            Path(audit).mkdir(exist_ok=True, parents=True)
            info = dict(case=spec['name'], role=role, seed=spec['seed'], rows=total if rows is None else rows,
                        outputs=[dict(dtype=str(x.dtype), shape=list(x.shape)) for x in outputs])
            (Path(audit) / f"{spec['name']}.{role}.json").write_text(json.dumps(info))
        return outputs
