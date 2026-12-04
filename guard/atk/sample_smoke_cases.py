import json
import random
import argparse


BOUNDARY_SHAPE_CATEGORIES = {
    'empty_shape',
    'zero_dim',
    'scalar',
    'tiny_shape',
    'large_shape',
}


def iter_tensor_inputs(inputs):
    for input_group in inputs:
        if isinstance(input_group, list):
            for inp in input_group:
                if isinstance(inp, dict) and inp.get('type') in ['tensor', 'tensors']:
                    yield inp
        elif isinstance(input_group, dict) and input_group.get('type') in ['tensor', 'tensors']:
            yield input_group


def categorize_tensor_shape(shape):
    categories = []
    if not isinstance(shape, (list, tuple)):
        return categories

    has_zero_dim = False
    total = 1
    for dim in shape:
        if not isinstance(dim, int):
            return []
        if dim == 0:
            has_zero_dim = True
        total *= dim

    if len(shape) == 0:
        categories.append('empty_shape')
    elif has_zero_dim:
        categories.append('zero_dim')
    elif total == 1:
        categories.append('scalar')
    elif total <= 4:
        categories.append('tiny_shape')

    max_dim = max(shape) if shape else 0
    if max_dim >= 1024:
        categories.append('large_shape')

    return categories


def dedupe_categories(categories):
    return list(dict.fromkeys(categories))


def is_upper_border_case(case):
    return 'upper_border' in get_boundary_category(case)


def is_boundary_case(case):
    if case.get('is_boundary', False):
        return True
    if 'boundary_type' in case:
        return True
    if case.get('case_type') == 'boundary':
        return True

    description = case.get('description', '')
    if isinstance(description, str) and any(
        key in description.lower()
        for key in ['boundary', 'empty', 'infnan', 'scalar', 'border']
    ):
        return True

    tensor_inputs = list(iter_tensor_inputs(case.get('inputs', [])))
    for tensor_input in tensor_inputs:
        shape_categories = categorize_tensor_shape(tensor_input.get('shape', []))
        if any(category in BOUNDARY_SHAPE_CATEGORIES for category in shape_categories):
            return True

    case_text = json.dumps(case, ensure_ascii=False).lower()
    return any(
        key in case_text
        for key in ['infnan', 'lower_border', 'upper_border']
    )


def get_boundary_category(case):
    categories = []
    inputs = case.get('inputs', [])

    for tensor_input in iter_tensor_inputs(inputs):
        categories.extend(categorize_tensor_shape(tensor_input.get('shape', [])))

        x_dtype = tensor_input.get('dtype', '')
        if x_dtype in ['bf16', 'fp16', 'fp32', 'int32']:
            categories.append(f'dtype_{x_dtype}')

    case_text = json.dumps(case, ensure_ascii=False).lower()
    if 'infnan' in case_text:
        categories.append('infnan')
    if 'lower_border' in case_text:
        categories.append('lower_border')
    if 'upper_border' in case_text:
        categories.append('upper_border')

    categories = dedupe_categories(categories)
    if not categories:
        categories.append('general_boundary')

    return categories


def sample_boundary_cases_smart(boundary_cases, seed=42):
    random.seed(seed)

    category_groups = {}
    for case in boundary_cases:
        categories = get_boundary_category(case)
        for cat in categories:
            if cat not in category_groups:
                category_groups[cat] = []
            category_groups[cat].append(case)

    sampled = []
    sampled_ids = set()

    priority_categories = [
        'empty_shape',
        'zero_dim',
        'scalar',
        'tiny_shape',
        'large_shape',
        'dtype_bf16',
        'dtype_fp16',
        'dtype_fp32',
        'infnan',
        'lower_border',
        'upper_border',
        'general_boundary'
    ]

    for cat in priority_categories:
        if cat in category_groups:
            candidates = [c for c in category_groups[cat] if c['id'] not in sampled_ids]
            if candidates:
                selected = random.choice(candidates)
                sampled.append(selected)
                sampled_ids.add(selected['id'])

    return sampled, category_groups


def sample_smoke_cases(input_json, output_json, normal_count=25, boundary_mode='all', seed=42):
    with open(input_json, 'r') as f:
        data = json.load(f)

    if isinstance(data, list):
        cases = data
    else:
        cases = data.get('cases', data)

    boundary_cases = []
    normal_cases = []

    for i, case in enumerate(cases):
        if isinstance(case, dict):
            case_id = case.get('id', i)
            case.setdefault('id', case_id)

            if is_boundary_case(case):
                boundary_cases.append(case)
            else:
                normal_cases.append(case)

    boundary_cases = [case for case in boundary_cases if not is_upper_border_case(case)]

    random.seed(seed)

    sampled_normal = random.sample(normal_cases, min(normal_count, len(normal_cases)))

    sampled_boundary = []
    category_info = {}

    if boundary_mode == 'all':
        sampled_boundary = boundary_cases
    elif boundary_mode == 'smart':
        sampled_boundary, category_info = sample_boundary_cases_smart(boundary_cases, seed)
    else:
        try:
            count = int(boundary_mode)
            sampled_boundary = random.sample(boundary_cases, min(count, len(boundary_cases)))
        except ValueError:
            sampled_boundary = boundary_cases

    sampled_cases = sampled_normal + sampled_boundary

    with open(output_json, 'w') as f:
        json.dump(sampled_cases, f, indent=2)

    print(f"[INFO] 采样完成")
    print(f"[INFO] 原始用例总数: {len(cases)}")
    print(f"[INFO] 常规用例: {len(normal_cases)} -> 采样: {len(sampled_normal)}")
    print(f"[INFO] 边界用例: {len(boundary_cases)} -> 采样: {len(sampled_boundary)}")

    if category_info:
        print(f"[INFO] 边界用例分类覆盖:")
        for cat, cat_cases in category_info.items():
            has_sampled = any(c['id'] in [s['id'] for s in sampled_boundary] for c in cat_cases)
            status = "✅" if has_sampled else "❌"
            print(f"[INFO]   {status} {cat}: {len(cat_cases)}条")

    print(f"[INFO] 输出文件: {output_json}")

    return sampled_cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='随机采样冒烟测试用例')
    parser.add_argument('-i', '--input', required=True, help='输入用例 JSON 文件路径')
    parser.add_argument('-o', '--output', required=True, help='输出采样后用例 JSON 文件路径')
    parser.add_argument('-n', '--normal', type=int, default=25, help='常规用例采样数量')
    parser.add_argument('-b', '--boundary', default='smart', help='边界用例采样模式：all(全部测试)、smart(智能分类各抽1条)、具体数字(随机抽取N条)')
    parser.add_argument('-s', '--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()

    sample_smoke_cases(
        input_json=args.input,
        output_json=args.output,
        normal_count=args.normal,
        boundary_mode=args.boundary,
        seed=args.seed
    )
