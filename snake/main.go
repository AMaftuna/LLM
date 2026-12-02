package main

import (
	"os"
	"runtime"
)

func main() {
	runtime.GOMAXPROCS(1)
	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "sim":
			runSim(os.Args[2:])
			return
		case "arena":
			runArenaSim(os.Args[2:])
			return
		}
	}
	serve()
}
