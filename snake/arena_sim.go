package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"runtime/pprof"
	"slices"
	"strconv"
	"sync"
	"time"
)

type matchConfig struct {
	mode  gameMode
	nodes int
	depth int
	wall  time.Duration
	noDFS bool
}

type arenaPolicy func(*arenaBoard, *arenaState, int, *rand.Rand) int

func (cfg matchConfig) budget() searchBudget {
	b := searchBudget{nodes: cfg.nodes, depth: cfg.depth}
	if cfg.wall > 0 {
		b.deadline = time.Now().Add(cfg.wall)
	}
	return b
}

func (cfg matchConfig) policy(v3 bool, params arenaParams, duel Params) arenaPolicy {
	return func(b *arenaBoard, s *arenaState, who int, _ *rand.Rand) int {
		st := *s
		st.S[0], st.S[who] = st.S[who], st.S[0]
		budget := cfg.budget()
		if !v3 {
			g := arenaRequest(b, &st)
			m, _, _ := (DuelStrategy{Params: Tuned}).move(&g, budget)
			return m
		}
		var move int
		switch cfg.mode {
		case duels:
			g := arenaRequest(b, &st)
			move, _, _ = (DuelStrategy{Params: duel, Refutations: true}).move(&g, budget)
		case constrictor:
			move, _, _ = (ConstrictorStrategy{Params: params, NoDFS: cfg.noDFS}).move(b, &st, budget)
		case royale:
			move, _, _ = (RoyaleStrategy{params}).move(b, &st, budget)
		default:
			move, _, _ = (StandardStrategy{params}).move(b, &st, budget)
		}
		return move
	}
}

func arenaRequest(b *arenaBoard, s *arenaState) apiGame {
	g := apiGame{Turn: s.Turn}
	g.Game.Timeout = 500
	g.Game.Map = "standard"
	g.Game.Mode = modeNames[b.mode]
	g.Game.Ruleset.Name = "standard"
	if b.mode == constrictor || b.mode == royale {
		g.Game.Ruleset.Name, g.Game.Map = modeNames[b.mode], modeNames[b.mode]
	}
	g.Game.Ruleset.Settings.HazardDamagePerTurn = &b.HazDmg
	g.Game.Ruleset.Settings.Royale.ShrinkEveryNTurns = b.shrink
	g.Board.Width, g.Board.Height = b.W, b.H
	point := func(c int) apiPoint { return apiPoint{c % b.W, c / b.W} }
	for c := 0; c < b.N; c++ {
		if s.Food.Has(c) {
			g.Board.Food = append(g.Board.Food, point(c))
		}
		if s.Haz.Has(c) {
			g.Board.Hazards = append(g.Board.Hazards, point(c))
		}
	}
	for i := 0; i < s.Count; i++ {
		sn := &s.S[i]
		if !sn.Alive {
			continue
		}
		a := apiSnake{ID: strconv.Itoa(i), Health: sn.Health, Head: point(int(sn.Body[0])), Length: sn.Len}
		a.Body = make([]apiPoint, sn.Len)
		for j, c := range sn.Body[:sn.Len] {
			a.Body[j] = point(int(c))
		}
		g.Board.Snakes = append(g.Board.Snakes, a)
		if i == 0 {
			g.You = a
		}
	}
	return g
}

func newMatch(mode gameMode, seeds *rand.Rand) (*arenaBoard, arenaState) {
	b := &arenaBoard{Env: NewEnv(11, 11, false), mode: mode, shrink: 25}
	b.HazDmg = 15
	if mode == royale {
		b.HazDmg = 14
	}
	s := arenaState{Count: 4}
	if mode == duels {
		s.Count = 2
	}
	corners := [4]int{12, 20, 100, 108}
	midpoints := [4]int{16, 56, 64, 104}
	starts := &corners
	if seeds.Intn(2) == 1 {
		starts = &midpoints
	}
	for i, seat := range seeds.Perm(4)[:s.Count] {
		c := (*starts)[seat]
		s.S[i] = Snake{Len: 3, Health: 100, Alive: true, Body: [MaxBody]uint8{uint8(c), uint8(c), uint8(c)}}
		if mode != constrictor {
			s.Food.Set(60)
			if c < 56 {
				s.Food.Set(c + 11)
			} else {
				s.Food.Set(c - 11)
			}
		}
	}
	return b, s
}

func matchFood(b *arenaBoard, s *arenaState, rng *rand.Rand) {
	var blocked Bits
	for i := 0; i < s.Count; i++ {
		if sn := &s.S[i]; sn.Alive {
			for _, c := range sn.Body[:sn.Len] {
				blocked.Set(int(c))
			}
		}
	}
	var cells [256]int
	n := 0
	for c := 0; c < b.N; c++ {
		if !blocked.Has(c) && !s.Food.Has(c) {
			cells[n], n = c, n+1
		}
	}
	if n > 0 {
		s.Food.Set(cells[rng.Intn(n)])
	}
}

func shrinkHazards(b *arenaBoard, s *arenaState, z *safeZone, side int) {
	switch side {
	case 0:
		z.left++
	case 1:
		z.right--
	case 2:
		z.bottom++
	default:
		z.top--
	}
	for c := 0; c < b.N; c++ {
		x, y := c%b.W, c/b.W
		if x < z.left || x > z.right || y < z.bottom || y > z.top {
			s.Haz.Set(c)
		}
	}
}

type arenaResult struct {
	place float64
	won   bool
	turn  int
	cause deathCause
}

func runArenaGame(mode gameMode, seed int64, bots [arenaPlayers]arenaPolicy) [arenaPlayers]arenaResult {
	randomBoard := rand.New(rand.NewSource(seed))
	randomFood := rand.New(rand.NewSource(seed ^ 0x580321cd))
	randomZone := rand.New(rand.NewSource(seed ^ 0x289a4712))
	b, s := newMatch(mode, randomBoard)
	z := b.zone(&s.Haz)
	var botsRNG [arenaPlayers]*rand.Rand
	for i := 0; i < s.Count; i++ {
		botsRNG[i] = rand.New(rand.NewSource(seed ^ int64(97+i*541)))
	}
	var results [arenaPlayers]arenaResult
	const maxTurns = 500
	for s.Turn < maxTurns && activeSnakes(&s) > 1 {
		var moves [arenaPlayers]int
		for i := 0; i < s.Count; i++ {
			if s.S[i].Alive {
				moves[i] = bots[i](b, &s, i, botsRNG[i])
			}
		}
		before := activeSnakes(&s)
		next, dead := b.advance(&s, moves)
		alive := activeSnakes(&next)
		for i, cause := range dead {
			if cause != survived {
				results[i] = arenaResult{place: float64(alive+1+before) / 2, turn: next.Turn, cause: cause}
			}
		}
		s = next
		if mode == royale && s.Turn%b.shrink == 0 {
			shrinkHazards(b, &s, &z, randomZone.Intn(4))
		}
		if mode != constrictor && (s.Food == (Bits{}) || randomFood.Intn(100) < 15) {
			matchFood(b, &s, randomFood)
		}
	}
	remaining := activeSnakes(&s)
	for i := 0; i < s.Count; i++ {
		if s.S[i].Alive {
			results[i] = arenaResult{place: float64(1+remaining) / 2, won: remaining == 1, turn: s.Turn}
		}
	}
	return results
}

// The policies use the entire board and differ in food, centre, and geometry
// priorities. Fixed shallow search and the old production search form the
// rest of the opponent pool.
func tacticalRival(style int) arenaPolicy {
	return func(b *arenaBoard, s *arenaState, who int, rng *rand.Rand) int {
		blocked := b.occupied(s)
		own := b.choices(s, who, &blocked)
		best, value := own.dirs[0], -100000
		head := s.S[who].Body[0]
		for _, d := range own.dirs[:own.count] {
			cell := int(b.Nb[head][d])
			if cell < 0 || blocked.Has(cell) || b.health(s, who, cell) <= 0 {
				continue
			}
			room, area := pathCapacity(b.Env, cell, &blocked)
			v := room*(2+style) + area - (2-style)*int(b.Center[cell])
			if s.Haz.Has(cell) && !s.Food.Has(cell) {
				v -= 25
			}
			foodDist := noFood
			for c := 0; c < b.N; c++ {
				if s.Food.Has(c) {
					foodDist = min(foodDist, manh(b.Env, cell, c))
				}
			}
			if foodDist != noFood {
				v -= (max(0, 68-s.S[who].Health)/6 + style + 1) * foodDist
			}
			if s.Food.Has(cell) {
				v += 18 + max(0, 70-s.S[who].Health)
			}
			for i := 0; i < s.Count; i++ {
				a := &s.S[i]
				if i != who && a.Alive && a.Len >= s.S[who].Len && b.health(s, i, cell) > 0 {
					for _, n := range b.Nb[a.Body[0]] {
						if n == int16(cell) {
							v -= 300
						}
					}
				}
			}
			v += rng.Intn(5)
			if v > value {
				best, value = d, v
			}
		}
		return best
	}
}

type resultStats struct {
	games, wins, turns int
	places             float64
	deaths             [7]int
}

func (x *resultStats) add(g arenaResult) {
	x.games++
	x.turns += g.turn
	x.places += g.place
	if g.won {
		x.wins++
	}
	x.deaths[g.cause]++
}

func (x resultStats) print(label string) {
	n, rate := float64(x.games), float64(x.wins)/float64(x.games)
	z := 1.96
	den := 1 + z*z/n
	centre := (rate + z*z/(2*n)) / den
	half := z * math.Sqrt((rate*(1-rate)+z*z/(4*n))/n) / den
	fmt.Printf("%s n=%d wins=%d %.1f%% CI=[%.1f,%.1f] place=%.2f turns=%.1f losses",
		label, x.games, x.wins, 100*rate, 100*(centre-half), 100*(centre+half), x.places/n, float64(x.turns)/n)
	for i := 1; i < len(x.deaths); i++ {
		fmt.Printf(" %s=%d", deathLabels[i], x.deaths[i])
	}
	fmt.Printf(" no-death=%d\n", x.deaths[0])
}

func paramsFor(mode gameMode) arenaParams {
	switch mode {
	case constrictor:
		return constrictorParams
	case royale:
		return royaleParams
	default:
		return standardParams
	}
}

func series(cfg matchConfig, seed int64, seeds int, candidate, baseline arenaPolicy) (resultStats, resultStats) {
	var a, b resultStats
	players := arenaPlayers
	if cfg.mode == duels {
		players = 2
	}
	rivals := [3]arenaPolicy{tacticalRival(0), tacticalRival(1), cfg.policy(false, arenaParams{}, Params{})}
	rivalCfg := cfg
	rivalCfg.depth, rivalCfg.nodes, rivalCfg.wall = 1, 120, 0
	if cfg.mode != duels {
		p := paramsFor(cfg.mode)
		if cfg.mode == constrictor {
			p[5] = 0.85 // fixed opening geometry from the first candidate
		}
		rivals[2] = rivalCfg.policy(true, p, duelParams)
	}
	for j := 0; j < seeds; j++ {
		for seat := 0; seat < players; seat++ {
			for version, bot := range [2]arenaPolicy{baseline, candidate} {
				var bots [arenaPlayers]arenaPolicy
				bots[seat] = bot
				for k := 1; k < players; k++ {
					bots[(seat+k)%players] = rivals[(j+k-1)%len(rivals)]
				}
				r := runArenaGame(cfg.mode, seed+int64(j), bots)[seat]
				if version == 0 {
					b.add(r)
				} else {
					a.add(r)
				}
			}
		}
	}
	return a, b
}

func directSeries(cfg matchConfig, seed int64, seeds int, candidate, baseline arenaPolicy) (resultStats, resultStats) {
	var a, b resultStats
	players := arenaPlayers
	if cfg.mode == duels {
		players = 2
	}
	for j := 0; j < seeds; j++ {
		for seat := 0; seat < players; seat++ {
			other := (seat + 1 + j%(players-1)) % players
			var bots [arenaPlayers]arenaPolicy
			bots[seat], bots[other] = candidate, baseline
			for i := 0; i < players; i++ {
				if bots[i] == nil {
					bots[i] = tacticalRival((j + i) % 2)
				}
			}
			result := runArenaGame(cfg.mode, seed+int64(j), bots)
			a.add(result[seat])
			b.add(result[other])
		}
	}
	return a, b
}

func tuneArena(cfg matchConfig, seed int64, seeds, generations, restarts int, base arenaParams, duel Params) {
	rng := rand.New(rand.NewSource(seed))
	previous := cfg.policy(false, base, duel)
	score := func(a resultStats) float64 {
		return 2.0*float64(a.wins)/float64(a.games) - a.places/float64(a.games)
	}
	test := func(p arenaParams) float64 {
		d := duel
		if cfg.mode == duels {
			d = Params(p)
		}
		a, _ := series(cfg, seed, seeds, cfg.policy(true, p, d), previous)
		return score(a)
	}
	if cfg.mode == duels {
		base = arenaParams(duel)
	}
	global, high := base, math.Inf(-1)
	for start := 0; start < restarts; start++ {
		current := base
		sigma := 0.30
		if start > 0 {
			for i := range current {
				current[i] *= math.Exp(rng.NormFloat64() * sigma)
			}
		}
		current[6] = min(current[6], 0.95)
		best := test(current)
		fmt.Printf("start %d score %.3f weights %v\n", start, best, current)
		for iteration := 0; iteration < generations; iteration++ {
			next := current
			for k := 1 + rng.Intn(3); k > 0; k-- {
				i := rng.Intn(len(next))
				next[i] *= math.Exp(rng.NormFloat64() * sigma)
			}
			next[6] = min(next[6], 0.95)
			if candidate := test(next); candidate > best {
				current, best = next, candidate
				sigma = min(0.55, sigma*1.1)
				fmt.Printf("accept %d/%d score %.3f weights %v\n", start, iteration, best, current)
			} else {
				sigma = max(0.10, sigma*0.85)
			}
		}
		if best > high {
			high, global = best, current
		}
	}
	d := duel
	if cfg.mode == duels {
		d = Params(global)
	}
	fmt.Printf("selected training score %.3f weights %v\n", high, global)
	a, b := series(cfg, seed+100000, seeds, cfg.policy(true, global, d), previous)
	b.print("validation baseline")
	a.print("validation candidate")
}

func runArenaSim(args []string) {
	fs := flag.NewFlagSet("arena", flag.ExitOnError)
	mode := fs.String("mode", "constrictor", "standard | duels | royale | constrictor")
	seeds := fs.Int("seeds", 8, "seeds, rotated through every starting seat")
	seed := fs.Int64("seed", 10000, "first seed")
	nodes := fs.Int("nodes", 900, "per-move node cap (0 uses no cap)")
	depth := fs.Int("depth", 0, "max search depth override")
	wall := fs.Duration("wall", 0, "per-move wall budget")
	climb := fs.Int("climb", 0, "iterations per hill-climbing restart")
	restarts := fs.Int("restarts", 2, "independent parameter starts")
	weights := fs.String("weights", "", "optional JSON array of 7 candidate weights")
	direct := fs.Bool("head-to-head", false, "put both versions into the same games")
	noDFS := fs.Bool("no-dfs", false, "omit the isolated Constrictor path solver")
	profile := fs.String("cpuprofile", "", "optional local CPU profile file")
	oldLoad := fs.Bool("baseline-load", false, "measure the original concurrency policy")
	load := fs.Int("load", 0, "run HTTP handler load with 1, 2, or 4 simultaneous requests")
	samples := fs.Int("samples", 24, "load requests per mode")
	fs.Parse(args)
	mi := slices.Index(modeNames[:], *mode)
	if mi < 0 || *seeds < 1 || *nodes < 0 || (*nodes == 0 && *wall <= 0) || *restarts < 1 {
		fmt.Fprintln(os.Stderr, "invalid mode, seed count, or search limit")
		os.Exit(2)
	}
	if *profile != "" {
		w, err := os.Create(*profile)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		if err := pprof.StartCPUProfile(w); err != nil {
			w.Close()
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		defer w.Close()
		defer pprof.StopCPUProfile()
	}
	cfg := matchConfig{mode: gameMode(mi), nodes: *nodes, depth: *depth, wall: *wall, noDFS: *noDFS}
	if *load > 0 {
		if (*load != 1 && *load != 2 && *load != 4) || *samples < 1 {
			os.Exit(2)
		}
		runArenaLoad(cfg.mode, *seed, *samples, *load, *oldLoad)
		return
	}
	p, d := paramsFor(cfg.mode), duelParams
	if *weights != "" {
		var values []float64
		if err := json.Unmarshal([]byte(*weights), &values); err != nil || len(values) != len(p) {
			fmt.Fprintln(os.Stderr, "expected seven numeric JSON weights")
			os.Exit(2)
		}
		copy(p[:], values)
		copy(d[:], values)
	}
	if *climb > 0 {
		tuneArena(cfg, *seed, *seeds, *climb, *restarts, p, d)
		return
	}
	run := series
	if *direct {
		run = directSeries
	}
	a, b := run(cfg, *seed, *seeds, cfg.policy(true, p, d), cfg.policy(false, p, d))
	fmt.Printf("mode=%s seed=%d seeds=%d nodes=%d wall=%s head-to-head=%t\n", *mode, *seed, *seeds, *nodes, *wall, *direct)
	b.print("baseline ")
	a.print("candidate")
}

func runArenaLoad(mode gameMode, seed int64, samples, concurrency int, baseline bool) {
	h := handler()
	version := "v3"
	if baseline {
		h = baselineLoadHandler()
		version = "baseline"
	}
	payloads := make([][]byte, samples)
	for i := range payloads {
		b, s := newMatch(mode, rand.New(rand.NewSource(seed+int64(i))))
		randomZone := rand.New(rand.NewSource(seed + int64(i)*343))
		z := b.zone(&s.Haz)
		for s.Turn < 12+i%45 && activeSnakes(&s) == s.Count {
			var moves [arenaPlayers]int
			for j := 0; j < s.Count; j++ {
				moves[j] = tacticalRival(j%2)(b, &s, j, randomZone)
			}
			next, _ := b.advance(&s, moves)
			if activeSnakes(&next) < s.Count {
				break
			}
			s = next
			if mode == royale && s.Turn%b.shrink == 0 {
				shrinkHazards(b, &s, &z, randomZone.Intn(4))
			}
		}
		g := arenaRequest(b, &s)
		payloads[i], _ = json.Marshal(g)
	}
	times := make([]time.Duration, samples)
	failures := 0
	for i := 0; i < samples; i += concurrency {
		var wg sync.WaitGroup
		wait := make(chan struct{})
		invalid := make([]bool, min(concurrency, samples-i))
		var start time.Time
		for j := range invalid {
			wg.Add(1)
			go func(j int) {
				defer wg.Done()
				<-wait
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/move", bytes.NewReader(payloads[i+j])))
				times[i+j] = time.Since(start)
				var answer struct{ Move string }
				err := json.Unmarshal(rec.Body.Bytes(), &answer)
				invalid[j] = rec.Code != 200 || err != nil || !slices.Contains(dirName[:], answer.Move)
			}(j)
		}
		start = time.Now()
		close(wait)
		wg.Wait()
		for _, bad := range invalid {
			if bad {
				failures++
			}
		}
	}
	timeouts := 0
	for _, t := range times {
		if t >= 500*time.Millisecond {
			timeouts++
		}
	}
	slices.Sort(times)
	fmt.Printf("%s %s concurrency=%d requests=%d p50=%s p95=%s p99=%s max=%s timeout=%d bad=%d\n", version, modeNames[mode],
		concurrency, samples, percentile(times, 50), percentile(times, 95), percentile(times, 99),
		percentile(times, 100), timeouts, failures)
}

// The baseline keeps its search slot and one-ply fallback for the load
// comparison. It uses the same decoder and response protocol as v2.
func baselineLoadHandler() http.Handler {
	slot := make(chan struct{}, 1)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		var g apiGame
		if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20)).Decode(&g); err != nil {
			http.Error(w, "bad request", http.StatusBadRequest)
			return
		}
		budget := searchBudget{deadline: start.Add(budgetFor(&g)), nodes: 64000}
		select {
		case slot <- struct{}{}:
			defer func() { <-slot }()
		default:
			budget.depth, budget.nodes = 1, 24
		}
		m, _, _ := (DuelStrategy{Params: Tuned}).move(&g, budget)
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]string{"move": dirName[m]})
	})
}
