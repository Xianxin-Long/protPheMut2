"""Read the one-based substitutions shared by the feature encoders."""

from pathlib import Path


def read_mutations(path: str | Path) -> list[dict]:
    """按文件行序解析单个氨基酸替换。

    Args:
        path: 两列空白分隔的文本文件。忽略第一列，第二列形如 A12V，
            中间的整数是从 1 开始的残基位置。

    Returns:
        与输入顺序一致的记录列表。每条记录包含原始替换字符串 mutation、
        野生型氨基酸 wt、整数位置 position 和突变型氨基酸 mut。

    Raises:
        ValueError: 某行的字段数不等于二，或替换字符串中的位置无法转换为整数。
    """
    records = []
    with open(path) as handle:
        for line in handle:
            _, mutation = line.split()
            records.append({
                "mutation": mutation,
                "wt": mutation[0],
                "position": int(mutation[1:-1]),
                "mut": mutation[-1],
            })
    return records
