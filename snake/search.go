package main

import (
	"math"
	"math/bits"
	"time"
)

// Params controls territory, length, food access, hunger, confinement,
// mobility and centre preference, respectively.
type Params [7]float64

var Tuned = Params{0.802653233970477, 12.818662250127181, 14, 0.28, 4, 2.5, 0.45}

const (
	winScore  = 1e6
	drawScore = -100
	infinity  = 2 * winScore
)

type bound uint8

const (
	exact bound = iota
	lower
	upper
)

type searchEntry struct {
	key   uint64
	value float64
	depth int8
	move  int8
	reply int8
	kind  bound
}

type Engine struct {
	env         *Env
	P           Params
	deadline    time.Time
	maxNodes    int
	maxDepth    int
	nodes       int
	stopped     bool
	Depth       int
	table       *[4096]searchEntry
	refutations bool
}

func (en *Engine) terminal(s *State) (float64, bool) {
	switch {
	case !s.S[0].Alive && en.env.HasOpp && !en.env.Extra && !s.S[1].Alive:
		return drawScore, true
	case !s.S[0].Alive:
		return -winScore + float64(s.Ply), true
	case en.env.HasOpp && !en.env.Extra && !s.S[1].Alive:
		return winScore - float64(s.Ply), true
	}
	return 0, false
}

func stateKey(s *State) uint64 {
	h := uint64(s.Ply+1) * 0xd6e8feb86659fd93
	for _, food := range s.Food {
		h = bits.RotateLeft64(h^food, 19) * 0x9e3779b185ebca87
	}
	for i := range s.S {
		sn := &s.S[i]
		if !sn.Alive {
			h = ^h
			continue
		}
		h ^= uint64(sn.Len<<8 | sn.Health)
		for _, cell := range sn.Body[:sn.Len] {
			h = (bits.RotateLeft64(h, 9) ^ uint64(cell)) * 0x9e3779b185ebca87
		}
	}
	return h ^ (h >> 32)
}

func (en *Engine) order(s *State, who int, moves []int, occupied *Bits, preferred int) {
	if len(moves) < 2 {
		return
	}
	e := en.env
	sn := &s.S[who]
	other := &s.S[1-who]
	var scores [4]int
	for i, m := range moves {
		c := int(e.Nb[sn.Body[0]][m])
		score := -10000
		if c >= 0 && !occupied.Has(c) && int(e.ExtraRelease[c]) <= s.Ply+1 {
			score = -int(e.Center[c])
			survival := e.moveHealth(s, sn, c)
			switch {
			case survival <= 0:
				score -= 1000
			case !e.Constrictor && s.Food.Has(c):
				score += 22 + (100-sn.Health)/3
			case survival < sn.Health-1:
				score -= 12
			}
			for _, nb := range e.Nb[c] {
				if nb >= 0 && !occupied.Has(int(nb)) && int(e.ExtraRelease[nb]) <= s.Ply+2 {
					score += 8
				}
			}
			if other.Alive {
				for _, nb := range e.Nb[other.Body[0]] {
					if int(nb) == c && e.moveHealth(s, other, c) > 0 {
						switch {
						case sn.Len > other.Len:
							score += 15
						default:
							score -= 60
						}
						break
					}
				}
			}
			if who == 0 && e.Extra && s.Ply == 0 && int(e.ExtraThreat[c]) >= sn.Len {
				score -= 100
			}
		}
		if m == preferred {
			score += 20000
		}
		j := i
		for j > 0 && score > scores[j-1] {
			moves[j], scores[j] = moves[j-1], scores[j-1]
			j--
		}
		moves[j], scores[j] = m, score
	}
}

// ab searches a simultaneous turn as max(my move) of min(their reply).
// Each reply receives the current alpha and the tighter of beta and the
// reply's worst score so far.
func (en *Engine) ab(s *State, depth int, alpha, beta float64) (float64, int) {
	if (en.maxNodes > 0 && en.nodes >= en.maxNodes) ||
		(!en.deadline.IsZero() && en.nodes&31 == 0 && !time.Now().Before(en.deadline)) {
		en.stopped = true
		return 0, -1
	}
	en.nodes++
	if value, ok := en.terminal(s); ok {
		return value, -1
	}
	if depth == 0 {
		return en.eval(s), -1
	}

	alpha0, beta0 := alpha, beta
	preferred, refutation := -1, -1
	var slot *searchEntry
	var key uint64
	if en.table != nil {
		key = stateKey(s)
		slot = &en.table[key&uint64(len(en.table)-1)]
		if slot.depth > 0 && slot.key == key {
			preferred = int(slot.move)
			refutation = int(slot.reply)
			if int(slot.depth) == depth {
				if slot.kind == exact || (slot.kind == lower && slot.value >= beta) ||
					(slot.kind == upper && slot.value <= alpha) {
					return slot.value, preferred
				}
			}
		}
	}

	occupied := en.env.occupiedNext(s)
	var mine, theirs [4]int
	nm := en.env.moves(s, 0, &occupied, &mine)
	nt := en.env.moves(s, 1, &occupied, &theirs)
	en.order(s, 0, mine[:nm], &occupied, preferred)
	en.order(s, 1, theirs[:nt], &occupied, -1)
	best, bestMove, bestReply := -infinity, mine[0], theirs[0]
	for _, move := range mine[:nm] {
		worst, worstReply := infinity, theirs[0]
		replies := theirs
		if en.refutations && move == preferred {
			for i, reply := range replies[:nt] {
				if reply == refutation {
					copy(replies[1:i+1], replies[:i])
					replies[0] = reply
					break
				}
			}
		}
		for _, reply := range replies[:nt] {
			child := en.env.Step(s, [2]int{move, reply})
			v, _ := en.ab(&child, depth-1, alpha, min(beta, worst))
			if en.stopped {
				return 0, -1
			}
			if v < worst {
				worst, worstReply = v, reply
			}
			if worst <= alpha {
				break
			}
		}
		if worst > best {
			best, bestMove, bestReply = worst, move, worstReply
		}
		alpha = max(alpha, best)
		if alpha >= beta {
			break
		}
	}

	if slot != nil {
		kind := exact
		switch {
		case best <= alpha0:
			kind = upper
		case best >= beta0:
			kind = lower
		}
		*slot = searchEntry{key: key, depth: int8(depth), move: int8(bestMove), reply: int8(bestReply), kind: kind, value: best}
	}
	return best, bestMove
}

func (en *Engine) Search(s *State) (int, float64) {
	en.nodes, en.Depth, en.stopped = 0, 0, false
	occupied := en.env.occupiedNext(s)
	var moves [4]int
	n := en.env.moves(s, 0, &occupied, &moves)
	if n == 1 {
		return moves[0], 0
	}
	en.order(s, 0, moves[:n], &occupied, -1)
	bestMove, bestValue := moves[0], 0.0
	if en.table != nil {
		clear(en.table[:])
	} else {
		en.table = new([4096]searchEntry)
	}
	depthLimit := en.maxDepth
	if depthLimit <= 0 {
		depthLimit = 24
	}
	for depth := 1; depth <= depthLimit; depth++ {
		value, move := en.ab(s, depth, -infinity, infinity)
		if en.stopped || move < 0 {
			break
		}
		bestMove, bestValue, en.Depth = move, value, depth
		if math.Abs(value) > winScore/2 {
			break
		}
	}
	return bestMove, bestValue
}
