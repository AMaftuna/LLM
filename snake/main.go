package main

import (
	"os"
	"runtime"
)

func main() {
	runtime.GOMAXPROCS(1)
	if len(os.Args) > 1 && os.Args[1] == "sim" {
		runSim(os.Args[2:])
		return
	}
	serve()
}
