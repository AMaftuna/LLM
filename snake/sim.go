package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"time"
)

// ---------- local 1v1 simulator (standard rules, 11x11) ----------

type Policy func(env *Env, s *State, rng *rand.Rand) int

func swapState(s *State) State {
	ns := *s
	ns.S[0], ns.S[1] = s.S[1], s.S[0]
	return ns
}

func countFood(f *Bits) int {
	n := 0
	for i := 0; i < 4; i++ {
		x := f[i]
		for x != 0 {
			x &= x - 1
			n++
		}
	}
	return n
}

func spawnFood(env *Env, st *State, rng *rand.Rand) {
	var occ Bits
	for i := 0; i < 2; i++ {
		for k := 0; k < st.S[i].Len; k++ {
			occ.Set(int(st.S[i].Body[k]))
		}
	}
	var free []int
	for c := 0; c < env.N; c++ {
		if !occ.Has(c) && !st.Food.Has(c) {
			free = append(free, c)
		}
	}
	if len(free) > 0 {
		st.Food.Set(free[rng.Intn(len(free))])
	}
}

// playGame returns 0 if p0 wins, 1 if p1 wins, -1 for a draw.
func playGame(seed int64, p0, p1 Policy) int {
	rng := rand.New(rand.NewSource(seed))
	rng0 := rand.New(rand.NewSource(seed ^ 0x1234abcd))
	rng1 := rand.New(rand.NewSource(seed ^ 0x4321dcba))
	env := NewEnv(11, 11, false)
	starts := [][2]int{{1, 1}, {1, 9}, {9, 1}, {9, 9}, {1, 5}, {5, 1}, {5, 9}, {9, 5}}
	a := rng.Intn(8)
	b := rng.Intn(7)
	if b >= a {
		b++
	}
	var st State
	for i, idx := range []int{a, b} {
		x, y := starts[idx][0], starts[idx][1]
		c := uint8(y*11 + x)
		sn := &st.S[i]
		sn.Alive, sn.Health, sn.Len = true, 100, 3
		sn.Body[0], sn.Body[1], sn.Body[2] = c, c, c
		dx, dy := 1, 1
		if x > 5 {
			dx = -1
		}
		if y > 5 {
			dy = -1
		}
		st.Food.Set((y+dy)*11 + x + dx)
	}
	if !(st.S[0].Body[0] == 60 || st.S[1].Body[0] == 60) {
		st.Food.Set(60)
	}
	for turn := 0; turn < 700; turn++ {
		m0 := p0(env, &st, rng0)
		sw := swapState(&st)
		m1 := p1(env, &sw, rng1)
		st = env.Step(&st, [2]int{m0, m1})
		switch {
		case !st.S[0].Alive && !st.S[1].Alive:
			return -1
		case !st.S[0].Alive:
			return 1
		case !st.S[1].Alive:
			return 0
		}
		if countFood(&st.Food) == 0 || rng.Float64() < 0.15 {
			spawnFood(env, &st, rng)
		}
	}
	return -1
}

// match plays `games` seeds twice (sides swapped). Returns wins of A, wins of B, draws.
func match(pa, pb Policy, games int, seed0 int64) (int, int, int) {
	var results [3]int // draws, wins of A, wins of B
	for i := 0; i < games; i++ {
		seed := seed0 + int64(i)
		results[playGame(seed, pa, pb)+1]++
		r := playGame(seed, pb, pa)
		if r >= 0 {
			r = 1 - r
		}
		results[r+1]++
	}
	return results[1], results[2], results[0]
}

// ---------- policies ----------

func engPolicy(p Params, nodes, depth int) Policy {
	en := Engine{P: p, maxNodes: nodes, maxDepth: depth}
	return func(env *Env, s *State, rng *rand.Rand) int {
		en.env = env
		m, _ := en.Search(s)
		return m
	}
}

func safeMoves(env *Env, s *State) []int {
	var mm [4]int
	n := env.Moves(s, 0, &mm)
	return mm[:n]
}

func manh(env *Env, a, b int) int {
	dx, dy := abs(a%env.W-b%env.W), abs(a/env.W-b/env.W)
	if env.Wrap {
		dx, dy = min(dx, env.W-dx), min(dy, env.H-dy)
	}
	return dx + dy
}

func nearestFood(env *Env, s *State, from int) int {
	best := 1000
	for c := 0; c < env.N; c++ {
		if s.Food.Has(c) {
			if d := manh(env, from, c); d < best {
				best = d
			}
		}
	}
	return best
}

// dangerous: a cell the opponent head can also reach while being >= my length
func headDanger(env *Env, s *State, cell int) bool {
	o := &s.S[1]
	if !o.Alive || o.Len < s.S[0].Len {
		return false
	}
	for d := 0; d < 4; d++ {
		if int(env.Nb[o.Body[0]][d]) == cell {
			return true
		}
	}
	return false
}

func randomPolicy(env *Env, s *State, rng *rand.Rand) int {
	m := safeMoves(env, s)
	return m[rng.Intn(len(m))]
}

func greedyPolicy(env *Env, s *State, rng *rand.Rand) int {
	m := safeMoves(env, s)
	best, bv := m[0], 1<<30
	for _, d := range m {
		nb := int(env.Nb[s.S[0].Body[0]][d])
		if nb < 0 {
			continue
		}
		v := nearestFood(env, s, nb)*10 + rng.Intn(3)
		if headDanger(env, s, nb) {
			v += 100
		}
		if v < bv {
			best, bv = d, v
		}
	}
	return best
}

func floodArea(env *Env, s *State, start int) int {
	var occ Bits
	for i := 0; i < 2; i++ {
		o := &s.S[i]
		if !o.Alive {
			continue
		}
		for k := 0; k < o.Len-1; k++ {
			occ.Set(int(o.Body[k]))
		}
	}
	var seen Bits
	stack := []int{start}
	seen.Set(start)
	n := 0
	for len(stack) > 0 {
		c := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		n++
		for d := 0; d < 4; d++ {
			nb := int(env.Nb[c][d])
			if nb < 0 || seen.Has(nb) || occ.Has(nb) {
				continue
			}
			seen.Set(nb)
			stack = append(stack, nb)
		}
	}
	return n
}

func floodPolicy(env *Env, s *State, rng *rand.Rand) int {
	m := safeMoves(env, s)
	best, bv := m[0], -1<<30
	for _, d := range m {
		nb := int(env.Nb[s.S[0].Body[0]][d])
		if nb < 0 {
			continue
		}
		v := floodArea(env, s, nb) * 10
		if s.S[0].Health < 50 {
			v -= nearestFood(env, s, nb)
		}
		if headDanger(env, s, nb) {
			v -= 500
		}
		v += rng.Intn(3)
		if v > bv {
			best, bv = d, v
		}
	}
	return best
}

func proxies() []struct {
	Name string
	P    Policy
} {
	return []struct {
		Name string
		P    Policy
	}{
		{"random-safe", randomPolicy},
		{"greedy-food", greedyPolicy},
		{"flood-fill", floodPolicy},
		{"depth-3 search", engPolicy(Params{0.8, 7, 8, 0.20, 3, 1.5, 0.4}, 0, 3)},
	}
}

// ---------- CLI ----------

func runSim(args []string) {
	fs := flag.NewFlagSet("sim", flag.ExitOnError)
	mode := fs.String("mode", "bench", "bench | climb | compare | latency")
	games := fs.Int("games", 25, "seeds per opponent, each played on both sides")
	nodes := fs.Int("nodes", 1500, "node budget per move")
	iters := fs.Int("iters", 10, "hill-climbing iterations")
	minutes := fs.Float64("minutes", 0, "hill-climbing time limit checked between iterations")
	seed := fs.Int64("seed", 1000, "first match seed or mutation seed")
	url := fs.String("url", "", "HTTP bot base URL")
	against := fs.String("against", "", "second HTTP bot base URL")
	budget := fs.Duration("budget", 0, "time budget of the in-process candidate in compare mode")
	params := fs.String("params", "", "optional JSON array of evaluation weights")
	fs.Parse(args)

	p := Tuned
	if *params != "" {
		var values []float64
		if err := json.Unmarshal([]byte(*params), &values); err != nil || len(values) != len(p) {
			fmt.Fprintln(os.Stderr, "-params requires seven JSON numbers")
			os.Exit(2)
		}
		copy(p[:], values)
	}
	if *games <= 0 || *nodes <= 0 {
		fmt.Fprintln(os.Stderr, "-games and -nodes must be positive")
		os.Exit(2)
	}

	switch *mode {
	case "bench":
		me := engPolicy(p, *nodes, 0)
		if *url != "" {
			bot := newHTTPBot(*url)
			defer bot.client.CloseIdleConnections()
			me = bot.move
		}
		for _, o := range proxies() {
			w, l, d := match(me, o.P, *games, *seed)
			printMatch(o.Name, w, l, d)
		}
	case "compare":
		requireURL(*url)
		bot := newHTTPBot(*url)
		defer bot.client.CloseIdleConnections()
		me := engPolicy(p, *nodes, 0)
		if *against != "" {
			other := newHTTPBot(*against)
			defer other.client.CloseIdleConnections()
			me = other.move
		} else if *budget > 0 {
			en := Engine{P: p, maxNodes: 64000}
			me = func(env *Env, s *State, _ *rand.Rand) int {
				en.env, en.deadline = env, time.Now().Add(*budget)
				m, _ := en.Search(s)
				return m
			}
		}
		w, l, d := match(me, bot.move, *games, *seed)
		printMatch(*url, w, l, d)
	case "climb":
		climb(p, *iters, *games, *nodes, *minutes, *seed)
	case "latency":
		requireURL(*url)
		testLatency(*url, *games, *seed)
	default:
		fmt.Fprintln(os.Stderr, "unknown sim mode:", *mode)
		os.Exit(2)
	}
}

func printMatch(name string, w, l, d int) {
	fmt.Printf("vs %-28s W %3d L %3d D %3d\n", name, w, l, d)
}

// The same seeds and opponent suite score the incumbent and each candidate.
// Keep the training seeds disjoint from the final benchmark.
func climb(cur Params, iters, games, nodes int, minutes float64, seed int64) {
	rng := rand.New(rand.NewSource(seed))
	start := time.Now()
	sigma := 0.35
	rivals := []Policy{floodPolicy, proxies()[3].P, engPolicy(cur, nodes, 0)}
	score := func(p Params) int {
		total := 0
		for i, rival := range rivals {
			w, _, d := match(engPolicy(p, nodes, 0), rival, games, seed+int64(i*1000))
			total += 2*w + d
		}
		return total
	}
	currentScore := score(cur)
	fmt.Printf("initial %d/%d %v\n", currentScore, 4*games*len(rivals), cur)
	for it := 1; it <= iters; it++ {
		if minutes > 0 && time.Since(start).Minutes() >= minutes {
			break
		}
		cand := cur
		for changes := 1 + rng.Intn(3); changes > 0; changes-- {
			i := rng.Intn(len(cand))
			cand[i] *= math.Exp(rng.NormFloat64() * sigma)
		}
		result := score(cand)
		fmt.Printf("it %2d  %d/%d", it, result, 4*games*len(rivals))
		if result > currentScore {
			cur, currentScore = cand, result
			fmt.Printf("  ACCEPT %v", cur)
		}
		fmt.Println()
		sigma = max(0.12, sigma*0.93)
	}
	out, _ := json.Marshal(cur)
	fmt.Printf("FINAL %s\n", out)
}
