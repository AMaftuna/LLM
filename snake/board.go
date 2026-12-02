package main

type Bits [4]uint64

func (b *Bits) Has(i int) bool { return (b[i>>6]>>(uint(i)&63))&1 == 1 }
func (b *Bits) Set(i int)      { b[i>>6] |= 1 << (uint(i) & 63) }
func (b *Bits) Clear(i int)    { b[i>>6] &^= 1 << (uint(i) & 63) }

const MaxBody = 257

type Snake struct {
	Body   [MaxBody]uint8
	Len    int
	Health int
	Alive  bool
}

type State struct {
	S    [2]Snake // our snake and the opponent included in the game tree
	Food Bits
	Ply  int
}

type Env struct {
	W, H, N      int
	Nb           [256][4]int16 // up, down, left, right; -1 = wall
	Center       [256]int16
	Colour       [256]uint8
	Haz          Bits
	HazDmg       int
	Wrap         bool
	Constrictor  bool
	HasOpp       bool
	Extra        bool
	ExtraRelease [256]int16
	ExtraThreat  [256]int16
}

var dirName = [4]string{"up", "down", "left", "right"}

func NewEnv(w, h int, wrap bool) *Env {
	e := &Env{W: w, H: h, N: w * h, HazDmg: 14, HasOpp: true, Wrap: wrap}
	dx := [4]int{0, 0, -1, 1}
	dy := [4]int{1, -1, 0, 0}
	for c := 0; c < e.N; c++ {
		x, y := c%w, c/w
		e.Colour[c] = uint8((x + y) & 1)
		if !wrap {
			e.Center[c] = int16(abs(2*x-w+1) + abs(2*y-h+1))
		}
		for d := 0; d < 4; d++ {
			nx, ny := x+dx[d], y+dy[d]
			if wrap {
				nx = (nx + w) % w
				ny = (ny + h) % h
			} else if nx < 0 || ny < 0 || nx >= w || ny >= h {
				e.Nb[c][d] = -1
				continue
			}
			e.Nb[c][d] = int16(ny*w + nx)
		}
	}
	return e
}

func (e *Env) moveHealth(s *State, sn *Snake, head int) int {
	if !e.Constrictor && s.Food.Has(head) {
		return 100
	}
	h := sn.Health - 1
	if e.Haz.Has(head) {
		h -= e.HazDmg
	}
	return h
}

func growTail(sn *Snake) {
	if sn.Len < MaxBody {
		sn.Body[sn.Len] = sn.Body[sn.Len-1]
		sn.Len++
	}
}

// Step applies a simultaneous turn. Out-of-bounds and depleted snakes are
// removed before collisions. Snakes dying in collisions still cause collisions.
func (e *Env) Step(s *State, moves [2]int) State {
	next := *s
	next.Ply++
	for i := range next.S {
		sn := &next.S[i]
		if !sn.Alive {
			continue
		}
		head := int(e.Nb[sn.Body[0]][moves[i]])
		if head < 0 {
			sn.Alive = false
			continue
		}
		sn.Health = e.moveHealth(s, sn, head)
		if sn.Health <= 0 {
			sn.Alive = false
			continue
		}
		copy(sn.Body[1:sn.Len], sn.Body[:sn.Len-1])
		sn.Body[0] = uint8(head)
		if !e.Constrictor && s.Food.Has(head) {
			growTail(sn)
			next.Food.Clear(head)
		}
	}

	var collision [2]bool
	for i := range next.S {
		sn := &next.S[i]
		if !sn.Alive {
			continue
		}
		head := sn.Body[0]
		if e.Extra && (int(e.ExtraRelease[head]) > next.Ply ||
			(i == 0 && next.Ply == 1 && int(e.ExtraThreat[head]) >= sn.Len)) {
			collision[i] = true
		}
		for j := range next.S {
			other := &next.S[j]
			if !other.Alive {
				continue
			}
			if j != i && head == other.Body[0] && sn.Len <= other.Len {
				collision[i] = true
			}
			for k := 1; k < other.Len; k++ {
				if head == other.Body[k] {
					collision[i] = true
					break
				}
			}
		}
	}
	for i := range next.S {
		sn := &next.S[i]
		sn.Alive = sn.Alive && !collision[i]
		if e.Constrictor && sn.Alive {
			sn.Health = 100
			if sn.Len == 1 || sn.Body[sn.Len-1] != sn.Body[sn.Len-2] {
				growTail(sn)
			}
		}
	}
	return next
}

func (e *Env) occupiedNext(s *State) Bits {
	var occupied Bits
	for i := range s.S {
		sn := &s.S[i]
		if !sn.Alive {
			continue
		}
		// Only omit a body when every direction would eliminate its snake
		// before the collision phase.
		for _, nb := range e.Nb[sn.Body[0]] {
			if nb >= 0 && e.moveHealth(s, sn, int(nb)) > 0 {
				for k := 0; k < sn.Len-1; k++ {
					occupied.Set(int(sn.Body[k]))
				}
				break
			}
		}
	}
	return occupied
}

func (e *Env) moves(s *State, who int, occupied *Bits, out *[4]int) int {
	sn := &s.S[who]
	if !sn.Alive {
		out[0] = 0
		return 1
	}
	n := 0
	for d, nb := range e.Nb[sn.Body[0]] {
		if nb < 0 || occupied.Has(int(nb)) || int(e.ExtraRelease[nb]) > s.Ply+1 ||
			e.moveHealth(s, sn, int(nb)) <= 0 {
			continue
		}
		out[n] = d
		n++
	}
	if n == 0 {
		// Distinct fatal directions can still differ in the simultaneous turn:
		// a body collision retains the snake as a collision participant.
		*out = [4]int{0, 1, 2, 3}
		return 4
	}
	return n
}

func (e *Env) Moves(s *State, who int, out *[4]int) int {
	occupied := e.occupiedNext(s)
	return e.moves(s, who, &occupied, out)
}
