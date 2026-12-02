package main

import (
	"strings"
	"sync"
	"time"
)

type gameMode uint8

const (
	standard gameMode = iota
	duels
	royale
	constrictor
)

var modeNames = [...]string{"standard", "duels", "royale", "constrictor"}

func explicitMode(g *apiGame) (gameMode, bool) {
	label := strings.ToLower(g.Game.Ruleset.Name + " " + g.Game.Map + " " + g.Game.Mode)
	switch {
	case strings.Contains(label, "constrictor"):
		return constrictor, true
	case strings.Contains(label, "royale") || strings.Contains(label, "hazard_shrink"):
		return royale, true
	case strings.Contains(label, "duel"):
		return duels, true
	case strings.EqualFold(g.Game.Mode, "standard"):
		return standard, true
	default:
		return standard, false
	}
}

type trackedGame struct {
	mode gameMode
	seen time.Time
}

type modeTracker struct {
	mu    sync.Mutex
	games map[string]trackedGame
}

func (t *modeTracker) mode(g *apiGame, start bool, now time.Time) gameMode {
	if mode, known := explicitMode(g); known {
		return mode
	}
	if g.Game.ID == "" {
		if (start || g.Turn == 0) && len(g.Board.Snakes) == 2 {
			return duels
		}
		return standard
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	mode := standard
	if start || g.Turn == 0 {
		if len(g.Board.Snakes) == 2 {
			mode = duels
		}
	} else if remembered, ok := t.games[g.Game.ID]; ok && now.Sub(remembered.seen) < 6*time.Hour {
		mode = remembered.mode
	}
	if len(t.games) >= 2048 {
		for id, entry := range t.games {
			if now.Sub(entry.seen) >= 6*time.Hour {
				delete(t.games, id)
			}
		}
	}
	if len(t.games) < 2048 {
		t.games[g.Game.ID] = trackedGame{mode, now}
	}
	return mode
}

func (t *modeTracker) end(id string) {
	t.mu.Lock()
	delete(t.games, id)
	t.mu.Unlock()
}

const arenaPlayers = 4

type arenaState struct {
	S     [arenaPlayers]Snake
	Food  Bits
	Haz   Bits
	Turn  int
	Count int
}

type arenaBoard struct {
	*Env
	mode   gameMode
	shrink int
}

func buildArena(g *apiGame, mode gameMode) (*arenaBoard, *arenaState) {
	w, h := g.Board.Width, g.Board.Height
	if w <= 0 || h <= 0 || w > 256/h || !validBody(g.You, w, h) || len(g.Board.Snakes) > arenaPlayers {
		return nil, nil
	}
	env := NewEnv(w, h, strings.Contains(g.Game.Ruleset.Name, "wrapped"))
	if n := g.Game.Ruleset.Settings.HazardDamagePerTurn; n != nil {
		env.HazDmg = min(max(*n, 0), 100)
	} else if mode == royale {
		env.HazDmg = 14
	}
	b := &arenaBoard{Env: env, mode: mode, shrink: g.Game.Ruleset.Settings.Royale.ShrinkEveryNTurns}
	if b.shrink <= 0 {
		b.shrink = 25
	}
	s := &arenaState{Turn: g.Turn, Count: 1}
	s.S[0] = toSnake(g.You, w)
	for _, o := range g.Board.Snakes {
		if o.ID != g.You.ID && validBody(o, w, h) && s.Count < arenaPlayers {
			s.S[s.Count] = toSnake(o, w)
			s.Count++
		}
	}
	for _, p := range g.Board.Food {
		if mode != constrictor && p.valid(w, h) {
			s.Food.Set(p.Y*w + p.X)
		}
	}
	for _, p := range g.Board.Hazards {
		if mode != constrictor && p.valid(w, h) {
			s.Haz.Set(p.Y*w + p.X)
		}
	}
	return b, s
}

type deathCause uint8

const (
	survived deathCause = iota
	wallDeath
	starved
	hazardDeath
	selfDeath
	bodyDeath
	headDeath
)

var deathLabels = [...]string{"alive", "wall", "starvation", "hazard", "self", "body", "head"}

func (b *arenaBoard) health(s *arenaState, i, cell int) int {
	if s.Food.Has(cell) || b.mode == constrictor {
		return 100
	}
	health := s.S[i].Health - 1
	if s.Haz.Has(cell) {
		health -= b.HazDmg
	}
	return health
}

func (b *arenaBoard) advance(s *arenaState, moves [arenaPlayers]int) (arenaState, [arenaPlayers]deathCause) {
	next := *s
	next.Turn++
	if b.mode == constrictor {
		next.Food = Bits{}
	}
	var died [arenaPlayers]deathCause
	var bodies [arenaPlayers]Bits
	var occupied Bits
	for i := 0; i < next.Count; i++ {
		a := &next.S[i]
		if !a.Alive {
			continue
		}
		cell := int(b.Nb[a.Body[0]][moves[i]])
		if cell < 0 {
			died[i], a.Alive = wallDeath, false
			continue
		}
		a.Health = b.health(s, i, cell)
		if a.Health <= 0 {
			died[i], a.Alive = starved, false
			if s.Haz.Has(cell) && b.HazDmg > 0 {
				died[i] = hazardDeath
			}
			continue
		}
		copy(a.Body[1:a.Len], a.Body[:a.Len-1])
		a.Body[0] = uint8(cell)
		if b.mode != constrictor && s.Food.Has(cell) {
			growTail(a)
			next.Food.Clear(cell)
		}
		for _, c := range a.Body[1:a.Len] {
			bodies[i].Set(int(c))
			occupied.Set(int(c))
		}
	}
	for i := 0; i < next.Count; i++ {
		a := &next.S[i]
		if !a.Alive {
			continue
		}
		h := int(a.Body[0])
		switch {
		case bodies[i].Has(h):
			died[i] = selfDeath
		case occupied.Has(h):
			died[i] = bodyDeath
		default:
			for j := 0; j < next.Count; j++ {
				o := &next.S[j]
				if i != j && o.Alive && a.Body[0] == o.Body[0] && a.Len <= o.Len {
					died[i] = headDeath
					break
				}
			}
		}
	}
	for i := 0; i < next.Count; i++ {
		a := &next.S[i]
		if b.mode == constrictor && a.Alive && (a.Len == 1 || a.Body[a.Len-1] != a.Body[a.Len-2]) {
			growTail(a)
		}
		a.Alive = a.Alive && died[i] == survived
	}
	return next, died
}

func (b *arenaBoard) occupied(s *arenaState) Bits {
	var occupied Bits
	for i := 0; i < s.Count; i++ {
		a := &s.S[i]
		if !a.Alive {
			continue
		}
		for _, n := range b.Nb[a.Body[0]] {
			if n >= 0 && b.health(s, i, int(n)) > 0 {
				for _, c := range a.Body[:a.Len-1] {
					occupied.Set(int(c))
				}
				break
			}
		}
	}
	return occupied
}

type arenaMoves struct {
	dirs   [4]int
	rank   [4]int
	count  int
	forced bool
}

func (b *arenaBoard) choices(s *arenaState, i int, blocked *Bits) arenaMoves {
	a := &s.S[i]
	var options arenaMoves
	if !a.Alive {
		options.count = 1
		return options
	}
	for d, n := range b.Nb[a.Body[0]] {
		if n < 0 || blocked.Has(int(n)) || b.health(s, i, int(n)) <= 0 {
			continue
		}
		options.dirs[options.count] = d
		options.count++
	}
	if options.count == 0 {
		options.dirs, options.count, options.forced = [4]int{0, 1, 2, 3}, 4, true
	}
	return options
}

func activeSnakes(s *arenaState) int {
	n := 0
	for i := 0; i < s.Count; i++ {
		if s.S[i].Alive {
			n++
		}
	}
	return n
}
