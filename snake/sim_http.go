package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand"
	"net/http"
	"os"
	"slices"
	"strings"
	"time"
)

type httpBot struct {
	url    string
	client *http.Client
}

func requireURL(url string) {
	if url == "" {
		fmt.Fprintln(os.Stderr, "sim mode requires -url")
		os.Exit(2)
	}
}

func newHTTPBot(url string) *httpBot {
	return &httpBot{url: strings.TrimRight(url, "/"), client: &http.Client{Timeout: 500 * time.Millisecond}}
}

func apiPosition(e *Env, s *State, turn int) apiGame {
	g := apiGame{Turn: turn}
	g.Game.Timeout, g.Game.Map = 500, "standard"
	g.Game.Ruleset.Name = "standard"
	g.Board.Width, g.Board.Height = e.W, e.H
	point := func(c int) apiPoint { return apiPoint{c % e.W, c / e.W} }
	for c := 0; c < e.N; c++ {
		if s.Food.Has(c) {
			g.Board.Food = append(g.Board.Food, point(c))
		}
		if e.Haz.Has(c) {
			g.Board.Hazards = append(g.Board.Hazards, point(c))
		}
	}
	for i, sn := range s.S {
		if !sn.Alive {
			continue
		}
		a := apiSnake{ID: fmt.Sprint(i), Health: sn.Health, Length: sn.Len, Head: point(int(sn.Body[0]))}
		for _, c := range sn.Body[:sn.Len] {
			a.Body = append(a.Body, point(int(c)))
		}
		g.Board.Snakes = append(g.Board.Snakes, a)
		if i == 0 {
			g.You = a
		}
	}
	return g
}

func (b *httpBot) request(payload []byte) (int, error) {
	res, err := b.client.Post(b.url+"/move", "application/json", bytes.NewReader(payload))
	if err != nil {
		return 0, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return 0, fmt.Errorf("%s: HTTP %d", b.url, res.StatusCode)
	}
	var m struct {
		Move string
	}
	if err := json.NewDecoder(res.Body).Decode(&m); err != nil {
		return 0, err
	}
	move := slices.Index(dirName[:], m.Move)
	if move < 0 {
		return 0, fmt.Errorf("%s: invalid move %q", b.url, m.Move)
	}
	return move, nil
}

func (b *httpBot) move(e *Env, s *State, _ *rand.Rand) int {
	payload, _ := json.Marshal(apiPosition(e, s, s.Ply))
	move, err := b.request(payload)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	return move
}

func percentile(sorted []time.Duration, pct int) time.Duration {
	return sorted[(len(sorted)*pct+99)/100-1].Round(time.Microsecond)
}

// Sample reproducible legal positions from seeded games. Include both opening
// and progressed positions and report round-trip times at the HTTP boundary.
func testLatency(url string, samples int, seed int64) {
	bot := newHTTPBot(url)
	defer bot.client.CloseIdleConnections()
	times := make([]time.Duration, 0, samples)
	capture := func(e *Env, s *State, rng *rand.Rand) int {
		if len(times) < samples && s.Ply%5 == 0 {
			payload, _ := json.Marshal(apiPosition(e, s, s.Ply))
			start := time.Now()
			_, err := bot.request(payload)
			times = append(times, time.Since(start))
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
		}
		return floodPolicy(e, s, rng)
	}
	for i := int64(0); len(times) < samples; i++ {
		playGame(seed+i, capture, floodPolicy)
	}
	slices.Sort(times)
	fmt.Printf("samples %d p50 %s p95 %s p99 %s max %s\n",
		samples, percentile(times, 50), percentile(times, 95), percentile(times, 99), percentile(times, 100))
}
