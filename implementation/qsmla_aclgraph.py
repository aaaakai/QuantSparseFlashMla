"""Static-length CSA inference with the QSMLA async-metadata implementation."""
import torch
import torch_npu
import qsmla
from qsmla_csa import run_csa


class StaticCSA:
    """Owns references to static buffers. Update their contents in place on the replay stream.

    Construct outside capture. Offsets and lengths are host integer sequences and
    define this instance. Build a new plan when those values or a tensor layout changes.
    """
    @torch.no_grad()
    def __init__(self, q, *, ori_kv, cmp_kv, ori_block_table, cmp_block_table,
                 cmp_sparse_indices, q_offsets, ori_lengths, cmp_lengths,
                 cmp_topk_length=None, cmp_mask_mode=3, softmax_scale=None,
                 return_softmax_lse=False):
        def host_tuple(values):
            if not isinstance(values, (list, tuple)) or not all(type(v) is int for v in values):
                raise TypeError('Pass a list or tuple of Python ints for offsets and lengths')
            return tuple(values)

        offsets, ori, cmp = map(host_tuple, (q_offsets, ori_lengths, cmp_lengths))
        self.device = q.device
        def metadata(values):
            return torch.tensor(values, dtype=torch.int32, device=self.device)

        ori_used = metadata(ori)
        cmp_used = metadata(cmp)
        self.operator = run_csa
        self.args = (q, ori_kv, ori_block_table, ori, offsets, cmp_kv, cmp_block_table,
                     cmp_sparse_indices, cmp_used, cmp_topk_length, 1, cmp_mask_mode,
                     softmax_scale, return_softmax_lse, cmp)
        # Use the public entry point for validation and compile its specializations before capture.
        qsmla.run(q, ori_kv=ori_kv, cmp_kv=cmp_kv, ori_block_table=ori_block_table,
                  cmp_block_table=cmp_block_table, cmp_sparse_indices=cmp_sparse_indices,
                  cu_seqlens_q=metadata(offsets), seqused_ori_kv=ori_used,
                  seqused_cmp_kv=cmp_used, cmp_topk_length=cmp_topk_length,
                  cmp_mask_mode=cmp_mask_mode, softmax_scale=softmax_scale,
                  return_softmax_lse=return_softmax_lse)
        if qsmla._model_span(offsets, 1, cmp_mask_mode, cmp_topk_length):
            from qsmla_csa_model import attention
            self.operator = attention
            self.args = (q, ori_kv, cmp_kv, ori_block_table, cmp_block_table,
                         cmp_sparse_indices, ori_used, cmp_used, return_softmax_lse, softmax_scale)
        self.graph = None

    @torch.no_grad()
    def run(self):
        """Record this call inside a caller-owned graph, or call capture() for a standalone one."""
        return self.operator(*self.args)

    @torch.no_grad()
    def capture(self):
        if self.graph is not None:
            raise RuntimeError('This plan already owns a graph')
        with torch.npu.device(self.device):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                outputs = self.run()
        self.graph, self.outputs = graph, outputs
        return self

    def replay(self):
        if self.graph is None:
            raise RuntimeError('Call capture() before replay()')
        with torch.npu.device(self.device):
            self.graph.replay()
        return self.outputs
