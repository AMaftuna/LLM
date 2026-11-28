package main

type territory struct {
	cells    int
	hazards  int
	mobility int
	food     float64
	foodCost int
}

const noFood = 1000

// control expands both sides in the same BFS layers. An equal-length tie
// blocks further expansion through that cell. Body cells open on their
// predicted release turn.
func (e *Env) control(s *State) [2]territory {
	var release [256]int16
	if e.Extra {
		for c, t := range e.ExtraRelease[:e.N] {
			if int(t) > s.Ply {
				release[c] = int16(int(t) - s.Ply)
			}
		}
	}

	var queue [256]uint8
	var owner [256]uint8 // 0 unseen, 1 and 2 players, 3 contested
	var distance, hazardCost [256]int16
	var result [2]territory
	hazards := e.Haz != (Bits{}) && e.HazDmg > 0
	back := 0
	for i := range s.S {
		sn := &s.S[i]
		result[i].foodCost = noFood
		if !sn.Alive {
			continue
		}
		head := sn.Body[0]
		owner[head] = uint8(i + 1)
		queue[back] = head
		back++
		for k, c := range sn.Body[:sn.Len] {
			free := int16(sn.Len - k)
			if e.Constrictor && k < sn.Len-1 {
				free = 512
			}
			release[c] = max(release[c], free)
		}
	}
	for front := 0; front < back; front++ {
		c := queue[front]
		side := owner[c]
		if side == 3 {
			continue
		}
		sn := &s.S[side-1]
		area := &result[side-1]
		d := distance[c]
		area.cells++
		if hazards && e.Haz.Has(int(c)) {
			area.hazards++
		}
		if d == 1 {
			area.mobility++
		}
		if d > 0 && !e.Constrictor && s.Food.Has(int(c)) {
			cost := int(d + hazardCost[c])
			area.foodCost = min(area.foodCost, cost)
			area.food += 1 / (1 + float64(cost))
		}
		for _, nb := range e.Nb[c] {
			if nb < 0 || release[nb] > d+1 ||
				(owner[nb] != 0 && distance[nb] <= d) {
				continue
			}
			cost := hazardCost[c]
			if hazards {
				food := !e.Constrictor && s.Food.Has(int(nb))
				decay := d + 1
				if food {
					decay--
				} else if e.Haz.Has(int(nb)) {
					cost += int16(e.HazDmg)
				}
				if cost > 0 && int(cost+decay) >= sn.Health {
					continue
				}
			}
			switch {
			case owner[nb] == 0:
				owner[nb], distance[nb], hazardCost[nb] = side, d+1, cost
				queue[back] = uint8(nb)
				back++
			case owner[nb] == side:
				hazardCost[nb] = min(hazardCost[nb], cost)
			case owner[nb] != 3:
				switch {
				case sn.Len > s.S[owner[nb]-1].Len:
					owner[nb], hazardCost[nb] = side, cost
				case sn.Len == s.S[owner[nb]-1].Len:
					owner[nb] = 3
				}
			}
		}
	}
	return result
}

func (en *Engine) eval(s *State) float64 {
	e := en.env
	areas := e.control(s)
	value := [2]float64{}
	for i := range s.S {
		sn := &s.S[i]
		if !sn.Alive {
			if i == 1 && e.Extra {
				value[i] = -25
			}
			continue
		}
		a := areas[i]
		room := float64(a.cells) - 0.65*float64(a.hazards)
		p := en.P
		value[i] = p[0]*room + p[5]*float64(a.mobility)
		if e.Constrictor {
			value[i] -= p[4] * float64(max(0, 12-a.cells))
			continue
		}
		value[i] += p[1]*float64(min(sn.Len, 12)) + 0.35*p[1]*float64(max(0, sn.Len-12))
		value[i] -= p[4] * float64(max(0, min(sn.Len+2, 18)-a.cells))
		value[i] -= p[6] * 0.5 * float64(e.Center[sn.Body[0]])
		value[i] += p[2] * a.food
		if a.foodCost < noFood {
			slack := sn.Health - a.foodCost
			value[i] -= p[3] * float64(max(0, 55-slack))
			value[i] -= p[3] * float64(4*max(0, 14-slack))
		} else {
			value[i] -= p[3] * float64(2*max(0, 55-sn.Health)+5*max(0, 24-sn.Health))
		}
	}
	return value[0] - value[1]
}
