package main

import "syscall/js"

func main() {
	// 1. Get a js.Value reference to the global 'window' object.
	window := js.Global()

	// 2. Get a reference to the 'console' object from 'window'.
	console := window.Get("console")

	// 3. Call the 'log' method on the 'console' object.
	console.Call("log", "Hello from Go WebAssembly!")

	// This code must be kept running to wait for browser events.
	<-make(chan struct{})
}
