from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.case_generator.generator.base_generator import CaseGenerator
from recipes import recipes


@GENERATOR_REGISTRY.register('qsmla_csa_matrix')
class CsaGenerator(CaseGenerator):
    def after_case_config(self, case_config):
        # CaseGenerator increments its index before invoking this hook.
        matrix = recipes()
        i = self.index - 1
        if not 0 <= i < len(matrix):
            raise ValueError(f'case index {i} outside the CSA matrix')
        case_config.strategy = {'csa': matrix[i]}
        spec = matrix[i]
        case_config.is_boundary = spec['feature'] != 'random' or spec['name'] in {
            'decode-kv1', 'decode-kv127', 'decode-kv128', 'decode-kv129', 'decode-kv2048',
            'empty-visible', 'prefill-8k-16k', 'prefill-129'}
        return case_config
