// Command resourceserver runs the OAuth 2.0 Resource Server on :9100.
package main

import (
	"log"
	"net/http"

	"resourceserver/internal/resource"
)

const addr = ":9100"

func main() {
	srv := resource.New(resource.Config{
		JWTSecret: []byte("super-secret-jwt-key"), // must match the auth server
	})

	log.Printf("resource server listening on %s", addr)
	if err := http.ListenAndServe(addr, srv.Routes()); err != nil {
		log.Fatal(err)
	}
}
