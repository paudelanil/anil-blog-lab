// Command client runs the OAuth 2.0 Client app (PhotoPrint) on :8080.
package main

import (
	"log"
	"net/http"

	"client/internal/app"
)

const addr = ":8080"

func main() {
	srv := app.New(app.Config{
		ClientID:     "photoprint",
		ClientSecret: "photoprint-super-secret",
		RedirectURI:  "http://localhost:8080/callback",
		AuthServer:   "http://localhost:9000",
		ResourceAPI:  "http://localhost:9100",
	})

	log.Printf("client app listening on %s", addr)
	if err := http.ListenAndServe(addr, srv.Routes()); err != nil {
		log.Fatal(err)
	}
}
