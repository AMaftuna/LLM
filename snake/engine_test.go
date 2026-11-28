package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func snake(health int, cells ...uint8) Snake {
	s := Snake{Len: len(cells), Alive: true, Health: health}
	copy(s.Body[:], cells)
	return s
}

func TestStep(t *testing.T) {
	t.Run("starved opponent stops blocking", func(t *testing.T) {
		e := NewEnv(5, 5, false)
		s := State{S: [2]Snake{snake(60, 10, 5, 0), snake(1, 11, 12, 13)}}
		n := e.Step(&s, [2]int{3, 0})
		if !n.S[0].Alive || n.S[1].Alive {
			t.Fatalf("starvation must remove the opponent before collisions: %+v", n.S)
		}
	})
	t.Run("out-of-bounds opponent stops blocking", func(t *testing.T) {
		e := NewEnv(5, 5, false)
		s := State{S: [2]Snake{snake(60, 5, 6, 7), snake(60, 0, 1, 2)}}
		n := e.Step(&s, [2]int{1, 2})
		if !n.S[0].Alive || n.S[1].Alive {
			t.Fatal("out-of-bounds snake was still included in collisions")
		}
	})
	t.Run("food in hazard saves one health", func(t *testing.T) {
		e := NewEnv(5, 5, false)
		e.Haz.Set(13)
		s := State{S: [2]Snake{snake(1, 12, 11, 10)}}
		s.Food.Set(13)
		n := e.Step(&s, [2]int{3, 0})
		a := &n.S[0]
		if !a.Alive || a.Health != 100 || a.Len != 4 || a.Body[2] != a.Body[3] || n.Food.Has(13) {
			t.Fatal("food must save health and duplicate the new tail")
		}
	})
	t.Run("head-to-head uses simultaneous lengths", func(t *testing.T) {
		e := NewEnv(5, 5, false)
		s := State{S: [2]Snake{snake(80, 11, 10, 5, 0), snake(80, 13, 14, 19)}}
		s.Food.Set(12)
		n := e.Step(&s, [2]int{3, 2})
		if !n.S[0].Alive || n.S[0].Len != 5 || n.S[1].Alive || n.S[1].Len != 4 {
			t.Fatal("both snakes must eat before the longer snake wins")
		}
		s.S[0].Len = 3
		n = e.Step(&s, [2]int{3, 2})
		if n.S[0].Alive || n.S[1].Alive {
			t.Fatal("equal-length heads must both die")
		}
	})
	t.Run("tail release and constrictor growth", func(t *testing.T) {
		e := NewEnv(5, 5, false)
		s := State{S: [2]Snake{snake(80, 6, 11, 12, 7)}}
		if n := e.Step(&s, [2]int{3, 0}); !n.S[0].Alive {
			t.Fatal("normal tail should vacate")
		}
		e.Constrictor = true
		s.S[0].Body[4], s.S[0].Len = 7, 5
		if n := e.Step(&s, [2]int{3, 0}); n.S[0].Alive {
			t.Fatal("doubled constrictor tail must still occupy its cell")
		}
		n := e.Step(&s, [2]int{2, 0})
		if !n.S[0].Alive || n.S[0].Health != 100 || n.S[0].Len != 6 {
			t.Fatal("constrictor snake must grow and reset health")
		}
	})
	t.Run("wrapped step", func(t *testing.T) {
		e := NewEnv(5, 5, true)
		s := State{S: [2]Snake{snake(80, 0, 5, 6)}}
		n := e.Step(&s, [2]int{2, 0})
		if !n.S[0].Alive || n.S[0].Body[0] != 4 {
			t.Fatal("head must wrap to opposite edge")
		}
	})
}

func TestContestedTerritoryBlocksExpansion(t *testing.T) {
	e := NewEnv(5, 1, false)
	s := State{S: [2]Snake{snake(80, 0, 0), snake(80, 4, 4)}}
	s.Food.Set(2)
	got := e.control(&s)
	if got[0].cells != 2 || got[1].cells != 2 || got[0].foodCost != noFood || got[1].foodCost != noFood {
		t.Fatalf("equal-length tie must leave a neutral cell: %+v", got)
	}
	s.S[0].Len++
	got = e.control(&s)
	if got[0].cells != 3 || got[0].foodCost != 2 {
		t.Fatalf("longer snake must control the tie: %+v", got)
	}
}

func TestTerritoryAccountsForHazardBeforeFood(t *testing.T) {
	e := NewEnv(5, 1, false)
	e.Haz.Set(1)
	s := State{S: [2]Snake{snake(15, 0, 0, 0)}}
	s.Food.Set(2)
	if got := e.control(&s)[0]; got.cells != 1 || got.foodCost != noFood {
		t.Fatalf("lethal hazard must block the path to food: %+v", got)
	}
	s.Food.Set(1)
	if got := e.control(&s)[0]; got.foodCost != 1 {
		t.Fatalf("food on a hazard should be reachable without hazard damage: %+v", got)
	}
}

func exhaustive(en *Engine, s *State, depth int) float64 {
	if value, ok := en.terminal(s); ok {
		return value
	}
	if depth == 0 {
		return en.eval(s)
	}
	var moves, replies [4]int
	n, k := en.env.Moves(s, 0, &moves), en.env.Moves(s, 1, &replies)
	best := -infinity
	for _, m := range moves[:n] {
		worst := infinity
		for _, r := range replies[:k] {
			next := en.env.Step(s, [2]int{m, r})
			worst = min(worst, exhaustive(en, &next, depth-1))
		}
		best = max(best, worst)
	}
	return best
}

func TestSearchMatchesExhaustiveAndKeepsCompletedDepth(t *testing.T) {
	e := NewEnv(5, 5, false)
	s := State{S: [2]Snake{snake(90, 6, 5, 0), snake(75, 17, 18, 19)}}
	s.Food.Set(12)
	s.Food.Set(22)
	en := Engine{env: e, P: Tuned, maxDepth: 4}
	_, got := en.Search(&s)
	if want := exhaustive(&en, &s, 4); got != want || en.Depth != 4 {
		t.Fatalf("pruned score %.6f at depth %d, exhaustive score %.6f", got, en.Depth, want)
	}

	en.maxDepth = 1
	wantMove, want := en.Search(&s)
	en.maxDepth, en.maxNodes = 4, en.nodes+1
	move, val := en.Search(&s)
	if move != wantMove || val != want || en.Depth != 1 || en.nodes != en.maxNodes {
		t.Fatalf("interrupted search returned move %d score %v at depth %d after %d nodes", move, val, en.Depth, en.nodes)
	}
}

func TestSearchAvoidsFoodInADeadEnd(t *testing.T) {
	e := NewEnv(4, 3, false)
	e.HasOpp, e.Extra = false, true
	e.ExtraRelease[0], e.ExtraRelease[2] = 512, 512
	s := State{S: [2]Snake{snake(45, 5, 6, 10)}}
	s.Food.Set(1)
	en := Engine{env: e, P: Tuned, maxDepth: 2}
	if m, _ := en.Search(&s); m == 1 {
		t.Fatal("eating in the dead end leaves no move on the next turn")
	}
}

func TestMultiplayerAvoidsAnotherLongerHead(t *testing.T) {
	e := NewEnv(7, 7, false)
	s := State{S: [2]Snake{snake(100, 16, 9, 8), snake(100, 18, 11, 12)}}
	g := apiPosition(e, &s, 0)
	g.Board.Snakes = append(g.Board.Snakes, apiSnake{
		ID: "third", Health: 100, Body: []apiPoint{{2, 4}, {1, 4}, {1, 5}, {1, 6}},
	})
	e, sPtr := build(&g)
	if !e.Extra || e.ExtraThreat[23] != 4 {
		t.Fatal("additional opponent's head threat must be tracked")
	}
	n := e.Step(sPtr, [2]int{0, 0})
	if n.S[0].Alive {
		t.Fatal("search must account for a possible lethal head collision with the third snake")
	}
	en := Engine{env: e, P: Tuned, maxDepth: 1}
	if m, _ := en.Search(sPtr); m == 0 {
		t.Fatal("search should avoid the third snake's threatened cell")
	}
	sPtr.S[1].Alive = false
	if _, terminal := en.terminal(sPtr); terminal {
		t.Fatal("primary opponent's death must leave a multiplayer game ongoing")
	}
}

func TestHTTPAndBudget(t *testing.T) {
	t.Setenv("SEARCH_MS", "500")
	e := NewEnv(11, 11, false)
	s := State{S: [2]Snake{snake(100, 22, 22, 22), snake(100, 98, 98, 98)}}
	g := apiPosition(e, &s, 0)
	if got := budgetFor(&g); got != 200*time.Millisecond {
		t.Fatalf("500 ms timeout produced budget %s", got)
	}
	g.Game.Timeout = 50
	if got := budgetFor(&g); got != 20*time.Millisecond {
		t.Fatalf("50 ms timeout produced budget %s", got)
	}
	g.Game.Timeout = 1
	body, err := json.Marshal(g)
	if err != nil {
		t.Fatal(err)
	}
	h := handler()
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/move", bytes.NewReader(body)))
	var result struct{ Move string }
	if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &result) != nil || result.Move == "" {
		t.Fatalf("invalid response %d %s", rec.Code, rec.Body)
	}
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/move", bytes.NewBufferString("{")))
	if rec.Code != 400 {
		t.Fatalf("invalid request returned HTTP %d", rec.Code)
	}
}
