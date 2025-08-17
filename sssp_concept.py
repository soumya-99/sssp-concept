import math
import heapq
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Union, Any, Optional

# --- Global State for the SSSP computation ---
# These dictionaries store the dynamic state of the shortest path algorithm.
# In a full-fledged library, these would typically be encapsulated within a class.
# Current estimated shortest path distance from source s to vertex v
d_hat: Dict[int, float] = {}
# Predecessor of v on the current estimated shortest path
pred: Dict[int, Optional[int]] = {}
# Number of edges in the current estimated shortest path from s to v
path_alpha: Dict[int, int] = {}

# --- Global Parameters derived from graph size (n) ---
k_param: int = 0      # Parameter k = floor(log^(1/3) n)
t_param: int = 0      # Parameter t = floor(log^(2/3) n)
N_vertices: int = 0   # Total number of vertices in the graph

# --- Type Alias for Graph Representation ---
# The graph is represented as an adjacency list: {u: {v: weight_uv}}
Graph = Dict[int, Dict[int, float]]

# --- Simplified Lemma 3.3 Data Structure ---


class SimplifiedLemma3_3_DataStructure:
    """
    A simplified conceptual implementation of the data structure described in Lemma 3.3.

    NOTE: This implementation does NOT rigorously adhere to the block-based linked list
    and self-balancing binary search tree structure described in the paper,
    which is crucial for the stated amortized time complexities (e.g., O(max{1, log(N/M)})
    for insert, O(L * max{1, log(L/M)}) for batch prepend).

    Instead, it uses Python's `heapq` (a min-heap) for pull functionality and manages
    inserts/batch prepends by adding items to the heap and using a `keys_in_ds` dictionary
    to track the most current valid value for each key, discarding stale entries during extraction.
    This simplification is made to demonstrate the overall algorithm structure within reasonable
    code complexity, but it means the precise theoretical time bounds of Lemma 3.3
    are NOT guaranteed by this specific Python code.
    """

    def __init__(self, M: int, B: float):
        self.M = M  # Integer parameter for the maximum size of subsets pulled
        self.B = B  # Upper bound for all values stored in the structure

        # The heap stores tuples: (value, path_alpha, vertex_id, pred_id, insertion_counter)
        # `insertion_counter` is used as a tie-breaker for heap operations if all other fields are identical.
        self.heap: List[Tuple[float, int, int, int, int]] = []

        # `keys_in_ds` tracks the currently valid (value, path_alpha, pred_id) for each `vertex_id`.
        # This helps in identifying and ignoring stale entries in the heap.
        self.keys_in_ds: Dict[int, Tuple[float, int, int]] = {}

        # Monotonically increasing counter for unique heap entry ordering
        self._insertion_counter: int = 0

    def Insert(self, key: int, value: float, alpha: int, pred_v_id: int):
        """
        Inserts a key/value pair into the data structure or updates its value if the key
        already exists and the new value represents a shorter path according to tie-breaking rules.
        """
        if key in self.keys_in_ds:
            old_value, old_alpha, old_pred_id = self.keys_in_ds[key]

            # Compare the new path (value, alpha, pred_v_id) with the old one.
            # Only update if the new path is strictly better according to lexicographical rules.
            if value > old_value:
                return  # New path is longer, no update.
            if value == old_value:
                if alpha > old_alpha:
                    return  # New path has more edges, no update.
                if alpha == old_alpha and pred_v_id >= old_pred_id:
                    # Tie in distance and path_alpha: prefer lexicographically smaller path (represented by smaller pred_v_id).
                    # New path is not lexicographically smaller, no update.
                    return

        # Add the new/updated entry to the heap. Stale entries will remain in the heap
        # but will be ignored when extracted due to the `keys_in_ds` check.
        entry = (value, alpha, key, pred_v_id, self._insertion_counter)
        heapq.heappush(self.heap, entry)
        # Update with the current valid state
        self.keys_in_ds[key] = (value, alpha, pred_v_id)
        self._insertion_counter += 1

    def BatchPrepend(self, L_items: List[Tuple[int, float, int, int]]):
        """
        Inserts multiple key/value pairs that are conceptually "smaller" than existing ones.
        In this simplified model, these are simply inserted using the standard `Insert` logic.
        """
        for key, value, alpha, pred_v_id in L_items:
            self.Insert(key, value, alpha, pred_v_id)

    def Pull(self) -> Tuple[Set[int], float]:
        """
        Returns a subset `S_prime` of keys associated with up to `M` smallest values,
        and an upper bound `x` that separates `S_prime` from the remaining values in the structure.
        """
        S_prime: Set[int] = set()

        # Extract up to M elements, skipping stale entries.
        while self.heap and len(S_prime) < self.M:
            value, alpha, key, pred_v_id, _ = heapq.heappop(self.heap)

            # Check if this heap entry is still the most current and valid one for the key
            if key in self.keys_in_ds and self.keys_in_ds[key] == (value, alpha, pred_v_id):
                S_prime.add(key)
                # Mark as pulled/processed by removing from keys_in_ds
                del self.keys_in_ds[key]
            # Else: it's a stale entry, simply discard it.

        x: float = self.B  # Default upper bound if no remaining values

        # If there are elements remaining in the heap, `x` is the value of the smallest one.
        if self.heap:
            # Clean up stale entries at the top of the heap before checking the minimum.
            while self.heap and self.heap not in self.keys_in_ds:
                heapq.heappop(self.heap)
            if self.heap:  # Check again after potential clean-up
                # The value (distance) of the smallest remaining element
                x = self.heap

        return S_prime, x

    def is_empty(self) -> bool:
        """Checks if the data structure is empty of valid entries."""
        # Clean up stale entries from the top of the heap before determining emptiness.
        while self.heap and self.heap not in self.keys_in_ds:
            heapq.heappop(self.heap)
        return not self.heap

# --- Algorithm 2: Base Case of BMSSP (Mini Dijkstra) ---


def BaseCase(B: float, S: Set[int], graph: Graph) -> Tuple[float, Set[int]]:
    """
    Algorithm 2: Base Case of BMSSP.
    Runs a mini Dijkstra-like algorithm from a single source `x` (S must be a singleton `{x}`).
    It finds closest vertices `v` from `x` such that `d(v) < B`, up to `k_param + 1` vertices.

    Args:
        B: The upper bound for distances to consider.
        S: A singleton set `{x}` where `x` is the source vertex for this mini-Dijkstra.
        graph: The graph adjacency list.

    Returns:
        A tuple `(B_prime, U)`, where `B_prime` is a new boundary and `U` is the set of
        complete vertices found in this base case.
    """
    if len(S) != 1:
        raise ValueError("BaseCase expects S to be a singleton set {x}.")

    x = next(iter(S))  # Get the single element from the set

    # `U0` accumulates vertices whose true distances (relative to `x` and `B`) are found.
    U0: Set[int] = set()

    # Priority queue for Dijkstra's: (current_dist, current_path_alpha, vertex_id, pred_id_in_heap)
    # The `pred_id_in_heap` is passed to the heap to assist with tie-breaking when extracting.
    H: List[Tuple[float, int, int, int]] = []

    # Push the starting vertex `x` into the heap. Its `d_hat[x]` is already its true distance.
    heapq.heappush(H, (d_hat[x], path_alpha[x], x, pred.get(x, -1)))

    # `candidates` temporarily stores distances of vertices added to `U0` before filtering by `B_prime`.
    candidates: Dict[int, float] = {}

    # Loop until the heap is empty or `k_param + 1` distinct vertices have been added to `U0`.
    while H and len(U0) < k_param + 1:
        current_d, current_alpha, u, current_pred_u = heapq.heappop(H)

        # Skip this entry if a shorter/better path to `u` has already been found and processed globally.
        # This handles "stale" entries in the heap from conceptual decrease-key operations.
        if current_d > d_hat.get(u, float('inf')) or \
           (current_d == d_hat.get(u, float('inf')) and current_alpha > path_alpha.get(u, float('inf'))) or \
           (current_d == d_hat.get(u, float('inf')) and current_alpha == path_alpha.get(u, float('inf')) and u >= current_pred_u):
            continue

        # If `u` is already in `U0`, it means its shortest path has already been finalized in this base case.
        if u in U0:
            continue

        U0.add(u)
        # Record its distance for later `B_prime` calculation
        candidates[u] = current_d

        # Relax outgoing edges from `u`
        for v, weight_uv in graph.get(u, {}).items():
            new_dist = current_d + weight_uv
            new_alpha = current_alpha + 1

            # Only consider paths whose total distance is strictly less than `B`.
            if new_dist < B:
                # Check relaxation condition `d̂[u] + wuv <= d̂[v]` and apply tie-breaking.
                current_v_d = d_hat.get(v, float('inf'))
                current_v_alpha = path_alpha.get(v, float('inf'))
                # Use float('inf') for comparison if `pred[v]` is None
                current_v_pred = pred.get(v, float('inf'))

                update_needed = False
                if new_dist < current_v_d:
                    update_needed = True
                elif new_dist == current_v_d:
                    if new_alpha < current_v_alpha:  # Prefer shorter path in terms of number of edges
                        update_needed = True
                    elif new_alpha == current_v_alpha and u < current_v_pred:  # Tie-breaking on predecessor ID
                        update_needed = True

                if update_needed:
                    d_hat[v] = new_dist
                    path_alpha[v] = new_alpha
                    pred[v] = u
                    # Push (dist, alpha, vertex, its_pred) to heap
                    heapq.heappush(H, (new_dist, new_alpha, v, u))

    # Determine the returned `B_prime` and final `U` based on the size of `U0`.
    B_prime: float
    final_U: Set[int]

    if len(U0) <= k_param:  # If we found `k_param` or fewer vertices (i.e., we exhausted reachable nodes or `B`)
        B_prime = B  # The boundary remains as the initial `B`.
        final_U = U0  # All found vertices are considered part of `U`.
    else:
        # Otherwise (we found `k_param + 1` or more vertices), `B_prime` is the distance of the
        # `(k_param + 1)`-th smallest distance found in `U0`.
        sorted_distances = sorted(candidates.values())
        if len(sorted_distances) > k_param:
            # The (k+1)-th smallest distance
            B_prime = sorted_distances[k_param]
        else:
            # Fallback, should ideally not be reached if `len(U0) > k_param`.
            # If it occurs, it indicates an edge case in exact `k+1` selection or distance ties.
            B_prime = max(sorted_distances) if sorted_distances else B

        # `U` consists of vertices in `U0` whose distances are strictly less than `B_prime`.
        final_U = {v for v, dist in candidates.items() if dist < B_prime}

    return B_prime, final_U

# --- Algorithm 1: Finding Pivots ---


def FindPivots(B: float, S: Set[int], graph: Graph) -> Tuple[Set[int], Set[int]]:
    """
    Algorithm 1: Finding Pivots.
    Performs `k_param` steps of relaxation from vertices in `S` and identifies a set of "pivots" `P`.
    A pivot is a source vertex in `S` whose shortest path tree (within the relaxed subgraph)
    contains at least `k_param` vertices. It also returns `W`, the set of all vertices
    whose `d_hat` values were potentially updated or considered during this phase.

    Args:
        B: The upper bound for distances.
        S: The set of complete source vertices.
        graph: The graph adjacency list.

    Returns:
        A tuple `(P, W)`, where `P` is the set of pivot vertices, and `W` is the set of
        vertices encountered/updated during the `k_param` relaxation steps.
    """
    global d_hat, pred, path_alpha, k_param

    W: Set[int] = set(S)  # `W` initially contains all source vertices `S`.

    # `Wi_current_step` tracks the set of vertices whose outgoing edges will be relaxed in the *current* iteration.
    Wi_current_step: Set[int] = set(S)

    # Perform `k_param` steps of Bellman-Ford-like relaxation.
    # This phase updates global `d_hat` values for reachable vertices within the bound `B`.
    for i in range(k_param):  # `i` from 0 to `k_param - 1` for `k_param` steps
        # Vertices whose edges will be relaxed in the next step
        next_Wi: Set[int] = set()
        for u in Wi_current_step:
            if u not in graph:
                continue  # No outgoing edges from u
            for v, weight_uv in graph[u].items():
                new_dist = d_hat[u] + weight_uv
                new_alpha = path_alpha[u] + 1

                # Apply relaxation condition `d̂[u] + wuv <= d̂[v]` with tie-breaking.
                current_v_d = d_hat.get(v, float('inf'))
                current_v_alpha = path_alpha.get(v, float('inf'))
                # Using float('inf') for comparison if `pred[v]` is None
                current_v_pred = pred.get(v, float('inf'))

                update_needed = False
                if new_dist < current_v_d:
                    update_needed = True
                elif new_dist == current_v_d:
                    # Prefer shorter path (fewer edges)
                    if new_alpha < current_v_alpha:
                        update_needed = True
                    elif new_alpha == current_v_alpha and u < current_v_pred:  # Tie-breaking on predecessor ID
                        update_needed = True

                if update_needed:
                    d_hat[v] = new_dist
                    path_alpha[v] = new_alpha
                    pred[v] = u

                    if new_dist < B:  # Only add to `next_Wi` and `W` if within current bound `B`.
                        next_Wi.add(v)
                        W.add(v)

        # Move to the next set of vertices for relaxation.
        Wi_current_step = next_Wi.copy()

        # Check condition: if `|W| > k_param * |S|`, then `S` itself becomes the pivot set `P`.
        if len(W) > k_param * len(S):
            P = set(S)
            return P, W

    # If the `k_param` steps loop completes without early exit, then `|W| <= k_param * |S|`.
    # Now, identify pivots `P`. A vertex `u` in `S` is a pivot if it's the root of a shortest path
    # tree (implied by `d_hat` and `pred` values) that contains at least `k_param` vertices within `W`.

    # Build an adjacency list representing the implicit forest `F` (formed by `(pred[v], v)` edges).
    # This forest connects vertices within `W` back to their predecessors, which may be in `S` or `W`.
    F_adj: Dict[int, List[int]] = defaultdict(list)
    for v_node in W:
        p_node = pred.get(v_node)
        # Add edge (p_node, v_node) to F if `p_node` is relevant (in `S` or `W`).
        if p_node is not None and (p_node in W or p_node in S):
            F_adj[p_node].append(v_node)

    P: Set[int] = set()  # The set of identified pivots.

    # We need to compute the size of the subtree (in `F`) rooted at each `s_root` in `S`.
    # To ensure nodes are counted uniquely across different `s_root`'s DFS calls,
    # we can use a set to track nodes already visited in the *overall* pivot counting phase.
    nodes_already_counted_in_pivot_dfs: Set[int] = set()

    def dfs_calculate_subtree_size(current_node: int) -> int:
        """
        Helper function to calculate the size of a subtree within the forest `F` rooted at `current_node`.
        It avoids recounting nodes by checking `nodes_already_counted_in_pivot_dfs`.
        """
        if current_node in nodes_already_counted_in_pivot_dfs:
            return 0  # Node already visited/counted in a previous `s_root`'s subtree

        nodes_already_counted_in_pivot_dfs.add(current_node)
        size = 1  # Count the `current_node` itself

        for neighbor in F_adj[current_node]:
            size += dfs_calculate_subtree_size(neighbor)

        return size

    # Iterate through each vertex in `S` that is also part of `W` (meaning it was processed).
    for s_root in S:
        if s_root in W:
            # Calculate the size of the subtree rooted at `s_root` within `F`.
            # This accounts for all reachable nodes from `s_root` via `pred` links within `W`.
            subtree_size = dfs_calculate_subtree_size(s_root)

            # If the subtree size is `k_param` or more, `s_root` is a pivot.
            if subtree_size >= k_param:
                P.add(s_root)

    return P, W

# --- Algorithm 3: Bounded Multi-Source Shortest Path (BMSSP) ---


def BMSSP(l: int, B: float, S: Set[int], graph: Graph) -> Tuple[float, Set[int]]:
    """
    Algorithm 3: Bounded Multi-Source Shortest Path (BMSSP).
    This is the main recursive divide-and-conquer function of the algorithm.
    It works by iteratively finding pivots, making recursive calls to solve smaller subproblems,
    and relaxing edges to propagate distance updates.

    Args:
        l: Current recursion level.
        B: Upper bound for distances to consider in this call.
        S: Set of complete vertices whose outgoing edges might lead to incomplete vertices within `B`.
        graph: The graph adjacency list.

    Returns:
        A tuple `(B_prime, U)`, where `B_prime` is a new boundary (<= `B`) and `U` is the set of
        complete vertices found at this level within that boundary.
    """
    global d_hat, pred, path_alpha, k_param, t_param, N_vertices

    # Base case of the recursion: when level `l` is 0.
    if l == 0:
        return BaseCase(B, S, graph)

    # Step 1: Find Pivots. This identifies `P` (a smaller set of key sources) and `W` (processed vertices).
    P, W = FindPivots(B, S, graph)

    # Step 2: Initialize the specialized data structure `D` (from Lemma 3.3).
    # `M_param` is determined by the current level `l` and parameter `t_param`.
    # Ensure power is non-negative and M >= 1
    M_param = 2**((l - 1) * t_param) if (l - 1) * t_param >= 0 else 1
    D = SimplifiedLemma3_3_DataStructure(M_param, B)

    # Insert the identified pivots `P` into `D`.
    for x in P:
        # `d_hat[x]` for `x` in `P` is assumed to be its true (complete) distance from source `s`.
        D.Insert(x, d_hat[x], path_alpha[x], pred.get(x, -1))

    # Initialize variables for the main loop of this `BMSSP` call.
    if not P:
        B_prime_0 = B  # If no pivots, effectively no progress past initial boundary
    else:
        # Initial boundary for the first iteration (B'_0)
        B_prime_0 = min(d_hat[x] for x in P)

    # Accumulates all complete vertices found within this `BMSSP` call.
    current_U: Set[int] = set()
    # Tracks the boundary `B'_i` from the most recent recursive call.
    last_B_prime_i: float = B_prime_0

    # Calculate the maximum allowed size for `current_U` for this level, to detect "large workload".
    max_U_size_for_level = k_param * (2**(l * t_param))

    # Main loop: Repeats iterations as long as `current_U` is below its threshold and `D` is not empty.
    while len(current_U) < max_U_size_for_level and not D.is_empty():
        # Step 3: `Pull` a subset `Si` of `M_param` smallest-distance vertices from `D`,
        # and obtain `Bi`, which is an upper bound for `Si` and a lower bound for the rest of `D`.
        Bi, Si = D.Pull()

        # Step 4: Make a recursive call to `BMSSP` for the next lower level (`l-1`).
        # The recursive call uses `Bi` as its upper bound and `Si` as its source set.
        B_prime_i, Ui = BMSSP(l - 1, Bi, Si, graph)
        # Add the complete vertices found by the recursive call to `current_U`.
        current_U.update(Ui)
        last_B_prime_i = B_prime_i  # Update the last recorded `B'_i`.

        # Step 5: Relax edges from all newly completed vertices in `Ui`.
        # Propagate distance updates.
        # Collects items for batch prepending
        K_batch_prepend: List[Tuple[int, float, int, int]] = []

        for u_completed in Ui:
            if u_completed not in graph:
                continue  # No outgoing edges
            for v_neighbor, weight_uv in graph[u_completed].items():
                new_dist = d_hat[u_completed] + weight_uv
                new_alpha = path_alpha[u_completed] + 1

                # Apply relaxation and tie-breaking rules, similar to Dijkstra's.
                current_v_d = d_hat.get(v_neighbor, float('inf'))
                current_v_alpha = path_alpha.get(v_neighbor, float('inf'))
                current_v_pred = pred.get(v_neighbor, float('inf'))

                update_needed = False
                if new_dist < current_v_d:
                    update_needed = True
                elif new_dist == current_v_d:
                    if new_alpha < current_v_alpha:
                        update_needed = True
                    elif new_alpha == current_v_alpha and u_completed < current_v_pred:
                        update_needed = True

                if update_needed:
                    d_hat[v_neighbor] = new_dist
                    path_alpha[v_neighbor] = new_alpha
                    pred[v_neighbor] = u_completed

                    # Distinguish where to place `v_neighbor` based on its new distance:
                    # If distance falls into the current `[Bi, B)` range, directly insert to `D`.
                    if Bi <= new_dist < B:
                        D.Insert(
                            v_neighbor, d_hat[v_neighbor], path_alpha[v_neighbor], pred[v_neighbor])
                    # If distance falls into the `[B'_i, Bi)` range, add to `K` for batch prepending.
                    elif B_prime_i <= new_dist < Bi:
                        K_batch_prepend.append(
                            (v_neighbor, d_hat[v_neighbor], path_alpha[v_neighbor], pred[v_neighbor]))

        # Step 6: `BatchPrepend` collected items to `D`.
        # This includes vertices from `K_batch_prepend` and any vertices from `Si`
        # whose true distances (`d_hat[x_si]`) are now confirmed to be in the `[B'_i, Bi)` range.
        batch_items_to_add: List[Tuple[int, float, int, int]] = list(
            K_batch_prepend)
        for x_si in Si:
            # `x_si` was pulled from `D` but its precise distance was finalized by `BMSSP(l-1, Bi, Si)`.
            # If `d(x_si)` (which is now `d_hat[x_si]`) falls within `[B'_i, Bi)`, it needs to be "re-inserted"
            # at a higher priority for the current `BMSSP` call.
            if d_hat.get(x_si, float('inf')) >= B_prime_i and d_hat.get(x_si, float('inf')) < Bi:
                batch_items_to_add.append(
                    (x_si, d_hat[x_si], path_alpha[x_si], pred.get(x_si, -1)))

        D.BatchPrepend(batch_items_to_add)

    # Determine the final `B_prime` to be returned by this `BMSSP` call.
    final_return_B_prime: float
    if D.is_empty():  # If the loop finished because `D` is empty, it's a "successful execution".
        final_return_B_prime = B
    else:  # If the loop finished because `|current_U|` exceeded `max_U_size_for_level`, it's a "partial execution due to large workload".
        # In this case, `B_prime` is set to the `B'_i` from the last completed iteration.
        # The paper says `min{B'i, B}`
        final_return_B_prime = min(last_B_prime_i, B)

    # Finally, `U` must also include vertices from `W` (returned by `FindPivots`)
    # that are complete (`d_hat[x_w]` is true distance) and within the `final_return_B_prime`.
    # Vertices in `W` are already complete (true distances found) due to `FindPivots` properties.
    for x_w in W:
        if d_hat.get(x_w, float('inf')) < final_return_B_prime:
            current_U.add(x_w)

    return final_return_B_prime, current_U

# --- Main SSSP Algorithm Entry Point ---


def solve_sssp_directed_real_weights(n_val: int, m_val: int, edges: List[Tuple[int, int, float]], source: int) -> Dict[int, float]:
    """
    Implements the O(m log^(2/3) n)-time algorithm for single-source shortest paths (SSSP)
    on directed graphs with real non-negative edge weights, as described by Duan et al. (2025).

    Args:
        n_val: The total number of vertices in the graph (n).
        m_val: The total number of edges in the graph (m).
        edges: A list of tuples `(u, v, weight)` representing directed edges.
        source: The source vertex `s` for SSSP.

    Returns:
        A dictionary mapping each vertex to its shortest path distance from the source.
        Only reachable vertices with finite distances will be included.

    IMPORTANT NOTES ON PRACTICALITY AND THEORETICAL COMPLEXITY:
    *   **Conceptual Implementation**: This Python code is a conceptual translation of a highly
        theoretical algorithm. It prioritizes clarity of the algorithmic steps over strict
        adherence to the performance-critical low-level data structure optimizations.
    *   **Lemma 3.3 Simplification**: The stated O(m log^(2/3) n) time complexity of the algorithm
        is heavily dependent on the highly optimized `Lemma 3.3` data structure (a block-based
        linked list with a self-balancing binary search tree). The `SimplifiedLemma3_3_DataStructure`
        implemented here uses Python's `heapq` and dictionary lookups, which, while functional,
        do NOT guarantee the amortized time complexities described in the paper. A full,
        theoretically-compliant implementation of `Lemma 3.3` would be significantly more
        extensive and is beyond the scope of this single function demonstration.
    *   **Constant Degree Assumption**: The paper states that the algorithm "works on a graph with
        constant in-degrees and out-degrees". It also describes a transformation to achieve this.
        This implementation assumes the input `graph` is already in a suitable form or directly
        operates on it. It does NOT perform this graph transformation. If the input graph has
        high-degree vertices, the theoretical time complexity may not directly apply.
    *   **Global State**: The algorithm uses global variables (`d_hat`, `pred`, `path_alpha`) to manage
        the persistent state of shortest paths. In a larger software design, these would typically
        be encapsulated within a class.
    """
    global d_hat, pred, path_alpha, k_param, t_param, N_vertices

    N_vertices = n_val  # Store the total number of vertices globally.

    # Initialize global state for the SSSP problem.
    d_hat.clear()
    pred.clear()
    path_alpha.clear()

    # Build the graph adjacency list and initialize all vertex distances to infinity.
    graph: Dict[int, Dict[int, float]] = defaultdict(dict)
    for u, v, weight in edges:
        graph[u][v] = weight
        # Ensure all vertices referenced in edges are initialized.
        # It's better to iterate through `range(N_vertices)` to include isolated vertices too.

    # Initialize d_hat, path_alpha, and pred for all vertices
    for v_id in range(N_vertices):
        d_hat[v_id] = float('inf')
        path_alpha[v_id] = float('inf')
        pred[v_id] = None

    # Initialize the source vertex `s` with distance 0 and path length 0.
    d_hat[source] = 0.0
    path_alpha[source] = 0

    # Calculate parameters `k` and `t` based on `n` (total number of vertices).
    # `log^(1/3) n` means (log base 2 of n)^(1/3).
    # Ensure `n` is at least 2 for logarithm calculations to be meaningful.
    n_for_log_calc = max(2, N_vertices)
    k_param = math.floor(math.log(n_for_log_calc, 2)**(1/3))
    t_param = math.floor(math.log(n_for_log_calc, 2)**(2/3))

    # Ensure `k_param` and `t_param` are at least 1 to avoid issues like division by zero
    # or creating zero-sized data structures or iterations.
    k_param = max(1, k_param)
    t_param = max(1, t_param)

    # Calculate the maximum recursion level `l_max_level` for the top-level call.
    l_max_level = math.ceil(math.log(n_for_log_calc, 2) /
                            t_param) if n_for_log_calc > 1 else 0

    # Make the main call to the `BMSSP` algorithm.
    # The initial call uses the highest level, the source vertex `s`, and an infinite upper bound.
    final_boundary, final_complete_vertices_U = BMSSP(
        l_max_level, float('inf'), {source}, graph)

    # According to the paper, at the top level call, `U` will contain all vertices,
    # and their shortest paths will have been found (assuming all vertices are reachable from `s`).

    # Filter `d_hat` to include only reachable vertices with finite distances.
    result_distances = {v: d_hat[v] for v in range(
        N_vertices) if d_hat[v] != float('inf')}

    return result_distances
