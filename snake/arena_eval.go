package main

type arenaFeatures struct {
	cells, safe, moves, cost int
	food                     float64
}

func (b *arenaBoard) field(s *arenaState) [arenaPlayers]arenaFeatures {
	var out [arenaPlayers]arenaFeatures
	var owner, queue [256]uint8
	var depth, release, damage [256]int16
	back := 0
	for i := 0; i < s.Count; i++ {
		a := &s.S[i]
		out[i].cost = noFood
		if !a.Alive {
			continue
		}
		c := a.Body[0]
		owner[c] = uint8(i + 1)
		queue[back] = c
		back++
		for k, cell := range a.Body[:a.Len] {
			t := int16(a.Len - k)
			if b.mode == constrictor && k < a.Len-1 {
				t = 512
			}
			release[cell] = max(release[cell], t)
		}
	}
	for front := 0; front < back; front++ {
		c := queue[front]
		who := owner[c]
		if who == 255 {
			continue
		}
		a := &s.S[who-1]
		f := &out[who-1]
		f.cells++
		safe := !s.Haz.Has(int(c))
		if safe {
			f.safe++
		}
		d := depth[c]
		if d == 1 {
			f.moves++
		}
		if d > 0 && s.Food.Has(int(c)) {
			cost := int(d + damage[c])
			f.cost = min(f.cost, cost)
			if cost <= a.Health {
				f.food += 1 / float64(1+cost)
			}
		}
		for _, nb := range b.Nb[c] {
			if nb < 0 || release[nb] > d+1 || (owner[nb] != 0 && depth[nb] <= d) {
				continue
			}
			risk := damage[c]
			food := s.Food.Has(int(nb))
			if !food && s.Haz.Has(int(nb)) {
				risk += int16(b.HazDmg)
			}
			if risk > 0 && (int(d+risk) >= a.Health || (!food && int(d+1+risk) >= a.Health)) {
				continue
			}
			switch {
			case owner[nb] == 0:
				owner[nb], depth[nb], damage[nb] = who, d+1, risk
				queue[back] = uint8(nb)
				back++
			case owner[nb] == who:
				damage[nb] = min(damage[nb], risk)
			case owner[nb] != 255:
				if a.Len > s.S[owner[nb]-1].Len {
					owner[nb], damage[nb] = who, risk
				} else if a.Len == s.S[owner[nb]-1].Len {
					owner[nb] = 255
				}
			}
		}
	}
	return out
}

type safeZone struct {
	left, right, bottom, top int
}

func (b *arenaBoard) zone(hazards *Bits) safeZone {
	z := safeZone{left: b.W, right: -1, bottom: b.H, top: -1}
	for c := 0; c < b.N; c++ {
		if !hazards.Has(c) {
			x, y := c%b.W, c/b.W
			z.left, z.right = min(z.left, x), max(z.right, x)
			z.bottom, z.top = min(z.bottom, y), max(z.top, y)
		}
	}
	return z
}

func (z safeZone) exposure(x, y, untilShrink int) float64 {
	if z.right < z.left {
		return 0
	}
	outside := max(0, z.left-x, x-z.right) + max(0, z.bottom-y, y-z.top)
	if outside > 0 {
		return 1 + float64(outside)
	}
	exposed := 0
	for _, d := range [4]int{x - z.left, z.right - x, y - z.bottom, z.top - y} {
		if d == 0 {
			exposed++
		}
	}
	// The next edge is unknown. The expected number of newly hazardous
	// cells includes both directions on an axis only one cell wide.
	return float64(exposed) * float64(max(0, 8-untilShrink)) / 32
}
