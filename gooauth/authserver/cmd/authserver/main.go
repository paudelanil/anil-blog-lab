// Command authserver runs the OAuth 2.0 Authorization Server on :9000.
package main

import (
	"log"
	"net/http"

	"authserver/internal/auth"
)

const addr = ":9000"

func main() {
	srv := auth.New(auth.Config{
		Issuer:    "http://localhost:9000",
		JWTSecret: []byte("super-secret-jwt-key"), // shared with the resource server
		Clients: map[string]auth.Client{
			"photoprint": {
				Name:        "PhotoPrint",
				RedirectURI: "http://localhost:8080/callback",
				Secret:      "photoprint-super-secret",
			},
		},
	})

	log.Printf("authorization server listening on %s", addr)
	if err := http.ListenAndServe(addr, srv.Routes()); err != nil {
		log.Fatal(err)
	}
}
