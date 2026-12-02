package main

import (
	"math"
	"time"
)

type searchBudget struct {
	deadline time.Time
	nodes    int
	depth    int
}

type DuelStrategy struct {
	Params      Params
	Refutations bool
}
type StandardStrategy struct{ Params arenaParams }
type RoyaleStrategy struct{ Params arenaParams }
type ConstrictorStrategy struct {
	Params arenaParams
	NoDFS  bool
}

// Territory, strongest opponent, length, hunger, hazards, geometry, risk.
type arenaParams [7]float64

var standardParams = arenaParams{0.95, 0.65, 12, 0.11, 0, 0, 0.34}
var royaleParams = arenaParams{0.85, 0.60, 9, 0.19, 9, 0, 0.40}
var constrictorParams = arenaParams{1.15, 0.67, 0, 0, 0, 1.3258774946219394, 0.48}
var duelParams = Params{0.82, 16, 15, 0.30, 4.8, 2.5, 0.38}

func (p DuelStrategy) move(g *apiGame, budget searchBudget) (int, int, int) {
	e, s := build(g)
	if e == nil {
		return directionIndex(fallbackMove(g)), 0, 0
	}
	en := Engine{env: e, P: p.Params, deadline: budget.deadline, maxNodes: budget.nodes, maxDepth: budget.depth, refutations: p.Refutations}
	move, _ := en.Search(s)
	return move, en.Depth, en.nodes
}

func directionIndex(move string) int {
	for i, name := range dirName {
		if move == name {
			return i
		}
	}
	return 0
}

type arenaSearch struct {
	*arenaBoard
	p        arenaParams
	budget   searchBudget
	root     int
	nodes    int
	stopped  bool
	zone     safeZone
	dfs      bool
	rootRisk [4]bool
}

func (en *arenaSearch) take() bool {
	if (en.budget.nodes > 0 && en.nodes >= en.budget.nodes) ||
		(!en.budget.deadline.IsZero() && en.nodes&15 == 0 && !time.Now().Before(en.budget.deadline)) {
		en.stopped = true
		return false
	}
	en.nodes++
	return true
}

func (st StandardStrategy) move(b *arenaBoard, s *arenaState, budget searchBudget) (int, int, int) {
	en := arenaSearch{arenaBoard: b, p: st.Params, budget: budget, root: s.Turn}
	return en.search(s)
}

func (st RoyaleStrategy) move(b *arenaBoard, s *arenaState, budget searchBudget) (int, int, int) {
	en := arenaSearch{arenaBoard: b, p: st.Params, budget: budget, root: s.Turn, zone: b.zone(&s.Haz)}
	return en.search(s)
}

func (st ConstrictorStrategy) move(b *arenaBoard, s *arenaState, budget searchBudget) (int, int, int) {
	en := arenaSearch{arenaBoard: b, p: st.Params, budget: budget, root: s.Turn, dfs: !st.NoDFS}
	return en.search(s)
}

func (en *arenaSearch) scores(s *arenaState, options *[arenaPlayers]arenaMoves) {
	blocked := en.occupied(s)
	for i := 0; i < s.Count; i++ {
		a := &s.S[i]
		m := en.choices(s, i, &blocked)
		if a.Alive && !m.forced {
			for j, d := range m.dirs[:m.count] {
				cell := int(en.Nb[a.Body[0]][d])
				v := -int(en.Center[cell])
				lives := en.health(s, i, cell)
				if s.Food.Has(cell) {
					v += 20 + (100-a.Health)/2
				} else if lives < a.Health-1 {
					v -= 5 + en.HazDmg + max(0, 40-lives)
				}
				local, degree := 0, 0
				for _, n := range en.Nb[cell] {
					if n >= 0 && !blocked.Has(int(n)) && n != int16(a.Body[0]) {
						degree++
					}
				}
				v += 5 * degree
				if degree == 0 {
					v -= 40
				}
				if en.mode == constrictor {
					local, _ = pathCapacity(en.Env, cell, &blocked)
					v += local
				}
				for j := 0; j < s.Count; j++ {
					o := &s.S[j]
					if i == j || !o.Alive || en.health(s, j, cell) <= 0 {
						continue
					}
					for _, n := range en.Nb[o.Body[0]] {
						if n == int16(cell) {
							if o.Len >= a.Len {
								v -= 130
							} else {
								v += 12
							}
							break
						}
					}
				}
				m.rank[j] = v
			}
		}
		for j := 1; j < m.count; j++ {
			dir, score := m.dirs[j], m.rank[j]
			k := j
			for k > 0 && score > m.rank[k-1] {
				m.dirs[k], m.rank[k] = m.dirs[k-1], m.rank[k-1]
				k--
			}
			m.dirs[k], m.rank[k] = dir, score
		}
		options[i] = m
	}
}

func (en *arenaSearch) terminal(s *arenaState) (float64, bool) {
	alive := activeSnakes(s)
	if !s.S[0].Alive {
		if alive == 0 {
			return -3500, true
		}
		return -20000 - 700*float64(alive) + float64(s.Turn-en.root), true
	}
	if alive == 1 {
		return 20000 - float64(s.Turn-en.root), true
	}
	return 0, false
}

func (en *arenaSearch) eval(s *arenaState) float64 {
	if value, done := en.terminal(s); done {
		return value
	}
	field := en.field(s)
	p := en.p
	var occupied Bits
	if en.mode == constrictor {
		occupied = en.occupied(s)
	}
	mine, worst, sum, rivals := 0.0, math.Inf(-1), 0.0, 0.0
	for i := 0; i < s.Count; i++ {
		a := &s.S[i]
		if !a.Alive {
			continue
		}
		f := field[i]
		v := p[0]*float64(f.cells) + 2.3*float64(f.moves)
		c := int(a.Body[0])
		switch en.mode {
		case constrictor:
			room, total := pathCapacity(en.Env, c, &occupied)
			v += p[5]*float64(room) - 0.35*float64(total-room)
			v -= 3 * float64(max(0, 7-room))
		default:
			v += p[2] * (float64(min(a.Len, 13)) + 0.30*float64(max(0, a.Len-13)))
			v += 10 * f.food
			slack := a.Health - f.cost
			if f.cost >= noFood {
				slack = 2*a.Health - 60
			}
			v -= p[3] * float64(max(0, 72-slack)+5*max(0, 18-slack))
			v -= 3 * float64(max(0, min(a.Len+2, 20)-f.cells))
			if en.mode == royale {
				v += 0.7 * p[0] * float64(f.safe)
				until := max(0, en.shrink-en.root%en.shrink-(s.Turn-en.root))
				exposure := en.zone.exposure(c%en.W, c/en.W, until)
				v -= p[4] * exposure * (1 + float64(max(0, 60-a.Health))/36)
			}
		}
		if i == 0 {
			mine = v
		} else {
			worst, sum, rivals = max(worst, v), sum+v, rivals+1
		}
	}
	return mine - p[1]*worst - 0.20*sum/rivals + 13*float64(s.Count-1-int(rivals))
}

func (en *arenaSearch) outcomes(s *arenaState, opts *[arenaPlayers]arenaMoves, move, depth int, complete bool) float64 {
	var joint [arenaPlayers]int
	joint[0] = move
	worst, sum, weight := math.Inf(1), 0.0, 0.0
	var enumerate func(int, float64)
	enumerate = func(who int, w float64) {
		if en.stopped {
			return
		}
		if who == s.Count {
			if !en.take() {
				return
			}
			child, _ := en.advance(s, joint)
			v := en.eval(&child)
			if depth > 1 && math.Abs(v) < 3000 {
				var reply [arenaPlayers]arenaMoves
				en.scores(&child, &reply)
				v = en.layer(&child, &reply, depth-1, false)*0.82 + v*0.18
			}
			worst, sum, weight = min(worst, v), sum+w*v, weight+w
			return
		}
		m := &opts[who]
		n := m.count
		if !complete {
			n = 1
			if s.S[who].Alive && m.count > 1 &&
				manh(en.Env, int(s.S[0].Body[0]), int(s.S[who].Body[0])) <= 4 {
				n = 2
			}
		}
		for i, d := range m.dirs[:n] {
			joint[who] = d
			prob := 1 / float64(1+i)
			if m.forced {
				prob = 1
			}
			enumerate(who+1, w*prob)
		}
	}
	enumerate(1, 1)
	if en.stopped || weight == 0 {
		return 0
	}
	if depth == 1 && complete {
		en.rootRisk[move] = worst <= -3000
	}
	blend := en.p[6]
	if worst < -3000 {
		blend = max(blend, 0.65)
	}
	return blend*worst + (1-blend)*sum/weight
}

func (en *arenaSearch) layer(s *arenaState, opts *[arenaPlayers]arenaMoves, depth int, complete bool) float64 {
	best := math.Inf(-1)
	own := opts[0]
	for _, m := range own.dirs[:own.count] {
		best = max(best, en.outcomes(s, opts, m, depth, complete))
		if en.stopped {
			break
		}
	}
	return best
}

func (en *arenaSearch) isolated(s *arenaState, opts *[arenaPlayers]arenaMoves) (int, bool) {
	blocked := en.occupied(s)
	var reachable Bits
	head := s.S[0].Body[0]
	reachable.Set(int(head))
	var q [256]uint8
	q[0] = head
	end := 1
	for i := 0; i < end; i++ {
		for _, n := range en.Nb[q[i]] {
			if n >= 0 && !reachable.Has(int(n)) && !blocked.Has(int(n)) {
				reachable.Set(int(n))
				q[end] = uint8(n)
				end++
			}
		}
	}
	for i := 1; i < s.Count; i++ {
		if s.S[i].Alive {
			for _, n := range en.Nb[s.S[i].Body[0]] {
				if n >= 0 && reachable.Has(int(n)) {
					return 0, false
				}
			}
		}
	}
	best, length := opts[0].dirs[0], -1
	blocked.Set(int(head))
	for _, m := range opts[0].dirs[:opts[0].count] {
		cell := int(en.Nb[head][m])
		if cell >= 0 && !blocked.Has(cell) {
			n := longestPath(en.Env, cell, blocked, 256, en)
			if n > length {
				best, length = m, n
			}
		}
	}
	return best, length > 0
}

func (en *arenaSearch) search(s *arenaState) (int, int, int) {
	var opts [arenaPlayers]arenaMoves
	en.scores(s, &opts)
	own := opts[0]
	move := own.dirs[0]
	if own.count == 1 {
		return move, 0, en.nodes
	}
	if en.dfs && !own.forced && en.budget.depth != 1 {
		if best, ok := en.isolated(s, &opts); ok {
			return best, 0, en.nodes
		}
	}
	limit := en.budget.depth
	if limit <= 0 {
		limit = 3
	}
	depthDone := 0
	safe := false
	for depth := 1; depth <= limit; depth++ {
		best, value := move, math.Inf(-1)
		for _, m := range own.dirs[:own.count] {
			if depth > 1 && safe && en.rootRisk[m] {
				continue
			}
			v := en.outcomes(s, &opts, m, depth, depth == 1)
			if en.stopped {
				return move, depthDone, en.nodes
			}
			if depth == 1 && !en.rootRisk[m] && !safe {
				safe, value = true, math.Inf(-1)
			}
			if v > value && (!safe || !en.rootRisk[m]) {
				best, value = m, v
			}
		}
		move, depthDone = best, depth
		if math.Abs(value) > 16000 {
			break
		}
	}
	return move, depthDone, en.nodes
}
