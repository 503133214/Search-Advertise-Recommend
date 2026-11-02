# A1. 推荐日志 TopK 高频物品
# 给定用户历史交互的物品 ID 列表 item_ids，返回出现频率最高的 K 个物品。

# 要求：
# - 按出现次数从高到低排列。
# - 如果出现次数相同，物品 ID 小的优先。
# - 尽量实现 \(O(n\log k)\) 的时间复杂度。
# - 处理空数组、k=0 和 k 大于不同物品数量的情况。

def top_k_items(item_ids: list[int], k: int) -> list[int]:
    result = []
    if len(item_ids) == 0 or k == 0:
        return result

    dic = {}
    for ids in item_ids:
        if ids not in dic:
            dic[ids] = 0
        dic[ids] += 1

    # 按出现次数降序、物品 ID 升序排列
    sorted_items = sorted(dic.keys(), key=lambda x: (-dic[x], x))
    # 取前 K 个物品
    result = sorted_items[:k]

    return result


assert top_k_items([3,3,1,2,2,2,1,4], 2) == [2,1]
assert top_k_items([8,9,8,9,7], 2) == [8,9]
assert top_k_items([], 3) == []
assert top_k_items([5,5,2], 0) == []

