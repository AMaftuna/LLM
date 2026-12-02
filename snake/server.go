package main

import (
	"encoding/json"
	"log"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

type apiPoint struct {
	X int `json:"x"`
	Y int `json:"y"`
}

type apiSnake struct {
	ID     string     `json:"id"`
	Health int        `json:"health"`
	Body   []apiPoint `json:"body"`
	Head   apiPoint   `json:"head"`
	Length int        `json:"length"`
}

type apiGame struct {
	Game struct {
		ID      string `json:"id"`
		Map     string `json:"map"`
		Mode    string `json:"mode"`
		Source  string `json:"source"`
		Ruleset struct {
			Name     string `json:"name"`
			Settings struct {
				HazardDamagePerTurn *int `json:"hazardDamagePerTurn"`
				Royale              struct {
					ShrinkEveryNTurns int `json:"shrinkEveryNTurns"`
				} `json:"royale"`
			} `json:"settings"`
		} `json:"ruleset"`
		Timeout int `json:"timeout"`
	} `json:"game"`
	Turn  int `json:"turn"`
	Board struct {
		Height  int        `json:"height"`
		Width   int        `json:"width"`
		Food    []apiPoint `json:"food"`
		Hazards []apiPoint `json:"hazards"`
		Snakes  []apiSnake `json:"snakes"`
	} `json:"board"`
	You apiSnake `json:"you"`
}

func abs(a int) int {
	if a < 0 {
		return -a
	}
	return a
}

func (p apiPoint) valid(w, h int) bool {
	return p.X >= 0 && p.X < w && p.Y >= 0 && p.Y < h
}

func validBody(s apiSnake, w, h int) bool {
	if len(s.Body) == 0 || len(s.Body) > MaxBody {
		return false
	}
	for _, p := range s.Body {
		if !p.valid(w, h) {
			return false
		}
	}
	return true
}

func toSnake(a apiSnake, w int) Snake {
	s := Snake{Alive: true, Health: min(a.Health, 100), Len: len(a.Body)}
	for i, p := range a.Body {
		s.Body[i] = uint8(p.Y*w + p.X)
	}
	return s
}

func build(g *apiGame) (*Env, *State) {
	w, h := g.Board.Width, g.Board.Height
	if w <= 0 || h <= 0 || w > 256/h || !validBody(g.You, w, h) {
		return nil, nil
	}
	name := g.Game.Ruleset.Name
	e := NewEnv(w, h, strings.Contains(name, "wrapped"))
	e.Constrictor = strings.Contains(name, "constrictor") || strings.Contains(g.Game.Map, "constrictor")
	if d := g.Game.Ruleset.Settings.HazardDamagePerTurn; d != nil {
		e.HazDmg = min(max(*d, 0), 100)
	}
	st := &State{}
	for _, p := range g.Board.Hazards {
		if p.valid(w, h) {
			e.Haz.Set(p.Y*w + p.X)
		}
	}
	for _, p := range g.Board.Food {
		if p.valid(w, h) && !e.Constrictor {
			st.Food.Set(p.Y*w + p.X)
		}
	}
	st.S[0] = toSnake(g.You, w)
	nearest, nearestScore := -1, 10000
	for i, o := range g.Board.Snakes {
		if o.ID == g.You.ID || !validBody(o, w, h) {
			continue
		}
		head := o.Body[0]
		score := 4 * manh(e, int(st.S[0].Body[0]), head.Y*w+head.X)
		if len(o.Body) >= st.S[0].Len {
			score--
		}
		if score < nearestScore {
			nearest, nearestScore = i, score
		}
	}
	e.HasOpp = nearest != -1
	if !e.HasOpp {
		return e, st
	}
	st.S[1] = toSnake(g.Board.Snakes[nearest], w)
	for i, o := range g.Board.Snakes {
		if i == nearest || o.ID == g.You.ID || !validBody(o, w, h) {
			continue
		}
		e.Extra = true
		for k, p := range o.Body {
			c := p.Y*w + p.X
			t := int16(len(o.Body) - k)
			if e.Constrictor && k < len(o.Body)-1 {
				t = 512
			}
			e.ExtraRelease[c] = max(e.ExtraRelease[c], t)
		}
	}
	if e.Extra {
		occupied := e.occupiedNext(st)
		for i, o := range g.Board.Snakes {
			if i == nearest || o.ID == g.You.ID || !validBody(o, w, h) {
				continue
			}
			sn := toSnake(o, w)
			for _, nb := range e.Nb[sn.Body[0]] {
				if nb < 0 || occupied.Has(int(nb)) || e.ExtraRelease[nb] > 1 || e.moveHealth(st, &sn, int(nb)) <= 0 {
					continue
				}
				length := sn.Len
				if st.Food.Has(int(nb)) {
					length++
				}
				e.ExtraThreat[nb] = max(e.ExtraThreat[nb], int16(length))
			}
		}
	}
	return e, st
}

func fallbackMove(g *apiGame) string {
	w, h := g.Board.Width, g.Board.Height
	if w <= 0 || h <= 0 {
		return dirName[0]
	}
	blocked := map[apiPoint]bool{}
	for _, s := range g.Board.Snakes {
		for i := 0; i < len(s.Body)-1; i++ {
			blocked[s.Body[i]] = true
		}
	}
	for i := 0; i < len(g.You.Body)-1; i++ {
		blocked[g.You.Body[i]] = true
	}
	head := g.You.Head
	if len(g.You.Body) > 0 {
		head = g.You.Body[0]
	}
	if !head.valid(w, h) {
		return dirName[0]
	}
	offsets := [4]apiPoint{{0, 1}, {0, -1}, {-1, 0}, {1, 0}}
	for d, delta := range offsets {
		p := apiPoint{head.X + delta.X, head.Y + delta.Y}
		if strings.Contains(g.Game.Ruleset.Name, "wrapped") {
			p.X = (p.X + w) % w
			p.Y = (p.Y + h) % h
		}
		if p.valid(w, h) && !blocked[p] {
			return dirName[d]
		}
	}
	return dirName[0]
}

func budgetFor(g *apiGame) time.Duration {
	t := g.Game.Timeout
	if t <= 0 {
		t = 500
	}
	maximum := min(210, max(1, min(t, 1000)*2/5))
	ms := min(maximum, 175)
	if n, err := strconv.Atoi(os.Getenv("SEARCH_MS")); err == nil && n > 0 {
		ms = min(n, maximum)
	}
	return time.Duration(ms) * time.Millisecond
}

// Keep each mode on the validated baseline until its candidate is selected.
var enabledModes = [4]bool{true, false, true, true}

func liveBudget(g *apiGame, start time.Time, active int) searchBudget {
	full := budgetFor(g)
	active = max(1, active)
	wall := full * 2 / time.Duration(active+1)
	return searchBudget{deadline: start.Add(wall), nodes: 64000 / active}
}

func variantMove(g *apiGame, mode gameMode, budget searchBudget, candidate bool) (int, int, int) {
	if !candidate {
		return (DuelStrategy{Params: Tuned}).move(g, budget)
	}
	if mode == duels {
		return (DuelStrategy{Params: duelParams, Refutations: true}).move(g, budget)
	}
	b, s := buildArena(g, mode)
	if b == nil {
		return (DuelStrategy{Params: Tuned}).move(g, budget)
	}
	switch mode {
	case constrictor:
		return (ConstrictorStrategy{Params: constrictorParams}).move(b, s, budget)
	case royale:
		return (RoyaleStrategy{royaleParams}).move(b, s, budget)
	default:
		return (StandardStrategy{standardParams}).move(b, s, budget)
	}
}

func handler() http.Handler {
	mux := http.NewServeMux()
	tracker := modeTracker{games: make(map[string]trackedGame)}
	var searching atomic.Int32
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]string{
			"apiversion": "1", "author": "maftuna", "color": "#e8590c",
			"head": "evil", "tail": "bolt", "version": "3.0",
		})
	})
	decode := func(w http.ResponseWriter, r *http.Request, g *apiGame) bool {
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(g); err != nil {
			http.Error(w, "bad request", http.StatusBadRequest)
			return false
		}
		return true
	}
	mux.HandleFunc("/start", func(w http.ResponseWriter, r *http.Request) {
		var g apiGame
		if decode(w, r, &g) {
			tracker.mode(&g, true, time.Now())
			w.WriteHeader(http.StatusOK)
		}
	})
	mux.HandleFunc("/end", func(w http.ResponseWriter, r *http.Request) {
		var g apiGame
		if decode(w, r, &g) {
			tracker.end(g.Game.ID)
			w.WriteHeader(http.StatusOK)
		}
	})
	mux.HandleFunc("/move", func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		var g apiGame
		if !decode(w, r, &g) {
			return
		}
		mode := tracker.mode(&g, false, start)
		active := int(searching.Add(1))
		defer searching.Add(-1)
		budget := liveBudget(&g, start, active)
		move, depth, nodes := variantMove(&g, mode, budget, enabledModes[mode])
		if os.Getenv("VERBOSE") != "" {
			log.Printf("turn %d mode=%s active=%d move=%s depth=%d nodes=%d took=%v",
				g.Turn, modeNames[mode], active, dirName[move], depth, nodes, time.Since(start))
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]string{"move": dirName[move]})
	})
	return mux
}

func serve() {
	port := os.Getenv("PORT")
	if port == "" {
		port = "8000"
	}
	server := &http.Server{
		Addr: ":" + port, Handler: handler(),
		ReadHeaderTimeout: 2 * time.Second, ReadTimeout: 3 * time.Second,
		WriteTimeout: 3 * time.Second, IdleTimeout: 30 * time.Second,
	}
	log.Printf("listening on :%s", port)
	log.Fatal(server.ListenAndServe())
}
