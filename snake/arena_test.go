package main

import (
	"encoding/json"
	"math/rand"
	"os"
	"slices"
	"testing"
	"time"
)

func TestArenaModeUsesOpeningRoster(t *testing.T) {
	tr := modeTracker{games: make(map[string]trackedGame)}
	g := apiGame{}
	g.Game.ID = "standard game"
	g.Game.Ruleset.Name = "standard"
	g.Board.Snakes = make([]apiSnake, 4)
	now := time.Now()
	if got := tr.mode(&g, true, now); got != standard {
		t.Fatalf("opening mode: %v", got)
	}
	g.Turn = 80
	g.Board.Snakes = g.Board.Snakes[:2]
	if got := tr.mode(&g, false, now); got != standard {
		t.Fatalf("standard must remain standard with two survivors: %v", got)
	}
	g.Game.ID, g.Turn = "duel", 0
	if got := tr.mode(&g, false, now); got != duels {
		t.Fatalf("duel opening: %v", got)
	}
	g.Turn = 10
	if got := tr.mode(&g, false, now); got != duels {
		t.Fatalf("duel must remain registered: %v", got)
	}
	tr.end(g.Game.ID)
	if got := tr.mode(&g, false, now); got != standard {
		t.Fatalf("an unknown late game must not be inferred from its survivors: %v", got)
	}
	g.Game.Map = "royale"
	if got := tr.mode(&g, false, now); got != royale {
		t.Fatalf("real Arena rules use standard and the royale map: %v", got)
	}
}

func TestFourHeadCollisionAndConstrictorTail(t *testing.T) {
	b := &arenaBoard{Env: NewEnv(7, 7, false), mode: standard}
	s := arenaState{Count: 4, S: [4]Snake{
		snake(100, 23, 22, 21, 28), snake(100, 25, 26, 27),
		snake(100, 17, 10, 3), snake(100, 31, 38, 45),
	}}
	s.Food.Set(24)
	next, died := b.advance(&s, [4]int{3, 2, 0, 1})
	if !next.S[0].Alive || next.S[0].Len != 5 || activeSnakes(&next) != 1 {
		t.Fatalf("all four heads ate and the longest must win: %v", died)
	}
	for i := 1; i < 4; i++ {
		if died[i] != headDeath || next.S[i].Len != 4 {
			t.Fatalf("opponent %d: %v", i, died[i])
		}
	}

	b.mode = constrictor
	s = arenaState{Count: 1, S: [4]Snake{snake(100, 8, 15, 16, 9, 9)}}
	next, died = b.advance(&s, [4]int{3})
	if next.S[0].Alive || died[0] != selfDeath {
		t.Fatal("duplicated Constrictor tail still occupies its cell")
	}
	next, _ = b.advance(&s, [4]int{2})
	if !next.S[0].Alive || next.S[0].Len != 6 || next.S[0].Health != 100 {
		t.Fatal("safe Constrictor move grows and maintains full health")
	}
}

func TestPathCapacityAtArticulation(t *testing.T) {
	e := NewEnv(3, 3, false)
	var blocked Bits
	for _, c := range []int{0, 2, 6, 8} {
		blocked.Set(c)
	}
	if capacity, area := pathCapacity(e, 4, &blocked); capacity != 2 || area != 5 {
		t.Fatalf("one entrance can use only one exit of the plus: got %d/%d", capacity, area)
	}
	search := &arenaSearch{budget: searchBudget{nodes: 200}}
	if n := longestPath(e, 4, blocked, 100, search); n != 2 {
		t.Fatalf("isolated path result %d", n)
	}
}

func TestShrinkForecastUsesSettings(t *testing.T) {
	g := apiGame{}
	g.Game.Map = "royale"
	g.Game.Ruleset.Settings.Royale.ShrinkEveryNTurns = 12
	damage := 8
	g.Game.Ruleset.Settings.HazardDamagePerTurn = &damage
	g.Board.Width, g.Board.Height = 5, 5
	g.You = apiSnake{Health: 8, Body: []apiPoint{{1, 0}, {0, 0}}}
	g.Board.Hazards = []apiPoint{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {0, 4}}
	b, s := buildArena(&g, royale)
	if b.shrink != 12 || b.HazDmg != 8 || b.health(s, 0, 0) >= 0 {
		t.Fatal("royale must apply damage and shrink settings")
	}
	z := b.zone(&s.Haz)
	if z.exposure(1, 2, 1) <= z.exposure(2, 2, 1) || z.exposure(1, 2, 12) != 0 {
		t.Fatal("the current edge becomes risky only near the next shrink")
	}
	s.Food.Set(0)
	if b.health(s, 0, 0) != 100 {
		t.Fatal("food overrides hazard damage")
	}
}

func TestArenaReplayRegressions(t *testing.T) {
	for i, mode := range modeNames {
		t.Run(mode, func(t *testing.T) {
			var fixture struct {
				Game     string
				Safe     []int
				Actual   int
				Replies  []int
				Position apiGame
			}
			data, err := os.ReadFile("testdata/replay-" + mode + ".json")
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(data, &fixture); err != nil {
				t.Fatal(err)
			}
			g := &fixture.Position
			m, _, _ := variantMove(g, gameMode(i), searchBudget{nodes: 1600}, enabledModes[i])
			if !slices.Contains(fixture.Safe, m) || m == fixture.Actual {
				t.Fatalf("game %s turn %d picked %s, recorded %s", fixture.Game, g.Turn, dirName[m], dirName[fixture.Actual])
			}
			b, s := buildArena(g, gameMode(i))
			var moves [arenaPlayers]int
			copy(moves[:], fixture.Replies)
			recorded, _ := b.advance(s, moves)
			moves[0] = m
			proposed, _ := b.advance(s, moves)
			if !proposed.S[0].Alive {
				t.Fatal("alternative fails against the recorded opponent moves")
			}
			if recorded.S[0].Alive {
				oldBlocks, newBlocks := b.occupied(&recorded), b.occupied(&proposed)
				oldRoom, _ := pathCapacity(b.Env, int(recorded.S[0].Body[0]), &oldBlocks)
				newRoom, _ := pathCapacity(b.Env, int(proposed.S[0].Body[0]), &newBlocks)
				if newRoom < oldRoom+5 {
					t.Fatalf("alternative should open a larger route: %d to %d", oldRoom, newRoom)
				}
			}
		})
	}
}

func TestCapacityBoundsExhaustiveSmallPaths(t *testing.T) {
	e := NewEnv(4, 4, false)
	rng := rand.New(rand.NewSource(42))
	var exact func(int, Bits) int
	exact = func(cell int, blocked Bits) int {
		blocked.Set(cell)
		best := 1
		for _, next := range e.Nb[cell] {
			if next >= 0 && !blocked.Has(int(next)) {
				best = max(best, 1+exact(int(next), blocked))
			}
		}
		return best
	}
	for i := 0; i < 128; i++ {
		var blocked Bits
		for cell := 1; cell < e.N; cell++ {
			if rng.Intn(3) == 0 {
				blocked.Set(cell)
			}
		}
		want := exact(0, blocked)
		capacity, _ := pathCapacity(e, 0, &blocked)
		if capacity < want {
			t.Fatalf("capacity %d is below exact path length %d for board %x", capacity, want, blocked)
		}
		search := &arenaSearch{budget: searchBudget{nodes: 20000}}
		if got := longestPath(e, 0, blocked, 20000, search); got != want {
			t.Fatalf("DFS path length %d, want %d", got, want)
		}
	}
}

func TestFinalWeightsSnapshot(t *testing.T) {
	data, err := os.ReadFile("strategy-params.json")
	if err != nil {
		t.Fatal(err)
	}
	var params map[string][7]float64
	if err := json.Unmarshal(data, &params); err != nil {
		t.Fatal(err)
	}
	duel := Tuned
	if enabledModes[duels] {
		duel = duelParams
	}
	for mode, expected := range map[gameMode][7]float64{
		duels: duel, standard: standardParams, royale: royaleParams, constrictor: constrictorParams,
	} {
		if params[modeNames[mode]] != expected {
			t.Fatalf("snapshot mismatch for %s", modeNames[mode])
		}
	}
}

func TestDuelRefutationOrderingKeepsMaximinValue(t *testing.T) {
	e := NewEnv(5, 5, false)
	s := State{S: [2]Snake{snake(90, 6, 5, 0), snake(75, 17, 18, 19)}}
	s.Food.Set(12)
	s.Food.Set(22)
	en := Engine{env: e, P: Tuned, maxDepth: 4, refutations: true}
	_, got := en.Search(&s)
	if exact := exhaustive(&en, &s, 4); en.Depth != 4 || got != exact {
		t.Fatalf("refutation ordering changed maximin value: depth %d got %v want %v", en.Depth, got, exact)
	}
}
