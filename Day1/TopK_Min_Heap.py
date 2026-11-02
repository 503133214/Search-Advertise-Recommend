
import heapq

def top_k_items(item_ids: list[int], k: int) -> list[int]:
    if not item_ids or k <= 0:
        return []

    # 1. 统计频率
    dic = {}
    for ids in item_ids:
        if ids not in dic:
            dic[ids] = 0
        dic[ids] += 1

    # 2. 维护大小为 K 的最小堆
    heap = []

    for ids in dic:
        heapq.heappush(heap, (dic[ids], -ids))

        if len(heap) > k:
            heapq.heappop(heap)

    # 3. 从堆中取出结果
    result = []

    while heap:
        count, neg_id = heapq.heappop(heap)
        result.append(-neg_id)

    # 4. 反转，得到从高到低的顺序
    result.reverse()

    return result


assert top_k_items([3,3,1,2,2,2,1,4], 2) == [2,1]
assert top_k_items([8,9,8,9,7], 2) == [8,9]
assert top_k_items([], 3) == []
assert top_k_items([5,5,2], 0) == []