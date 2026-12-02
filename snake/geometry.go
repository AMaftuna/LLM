package main

// pathCapacity bounds a simple path from start. A path can finish inside
// only one component hanging from a cut vertex. The colour bound applies
// when all edges of the graph alternate checkerboard colours.
func pathCapacity(e *Env, start int, blocked *Bits) (capacity, area int) {
	var seen [256]int16
	var clock int16
	var scan func(c, parent int) (low int16, colours [2]int)
	scan = func(c, parent int) (int16, [2]int) {
		clock++
		seen[c] = clock
		low, visit := clock, clock
		colour := int(e.Colour[c])
		var core, exit [2]int
		core[colour] = 1
		for _, n := range e.Nb[c] {
			nb := int(n)
			if nb < 0 || nb == parent || (nb != start && blocked.Has(nb)) {
				continue
			}
			if seen[nb] > 0 {
				low = min(low, seen[nb])
				continue
			}
			childLow, branch := scan(nb, c)
			low = min(low, childLow)
			if childLow < visit {
				core[0] += branch[0]
				core[1] += branch[1]
			} else {
				exit[0] = max(exit[0], branch[0])
				exit[1] = max(exit[1], branch[1])
			}
		}
		return low, [2]int{core[0] + exit[0], core[1] + exit[1]}
	}
	_, cc := scan(start, -1)
	area = int(clock)
	capacity = cc[0] + cc[1]
	if !e.Wrap || (e.W%2 == 0 && e.H%2 == 0) {
		colour := int(e.Colour[start])
		capacity = min(capacity, 2*cc[1-colour]+1, 2*cc[colour])
	}
	return capacity, area
}

// longestPath improves a constructive lower bound with bounded DFS. Branches
// whose remaining component cannot improve the lower bound are closed early.
func longestPath(e *Env, start int, blocked Bits, limit int, clock *arenaSearch) (best int) {
	steps := 0
	var search func(int, int)
	search = func(cell, length int) {
		if steps >= limit || !clock.take() {
			return
		}
		steps++
		best = max(best, length)
		blocked.Set(cell)
		var neighbors [4]int
		var degrees [4]int
		n := 0
		for _, next := range e.Nb[cell] {
			if next < 0 || blocked.Has(int(next)) {
				continue
			}
			degree := 0
			for _, further := range e.Nb[next] {
				if further >= 0 && !blocked.Has(int(further)) {
					degree++
				}
			}
			j := n
			for j > 0 && degree < degrees[j-1] {
				neighbors[j], degrees[j] = neighbors[j-1], degrees[j-1]
				j--
			}
			neighbors[j], degrees[j] = int(next), degree
			n++
		}
		for _, next := range neighbors[:n] {
			if n == 1 || length+8 > best {
				search(next, length+1)
				continue
			}
			room, _ := pathCapacity(e, next, &blocked)
			if length+room > best {
				search(next, length+1)
			}
		}
		blocked.Clear(cell)
	}
	search(start, 1)
	return best
}
