// Package auth implements the OAuth 2.0 Authorization Server: the /authorize,
// /approve and /token endpoints of the Authorization Code grant. Tokens are
// self-contained JWTs signed with an HMAC secret (HS256).
package auth

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"net/url"
	"time"
)

// Protocol values this service uses. Each module owns its own copy — the three
// servers are independent parties and do not share code.
const (
	grantAuthorizationCode = "authorization_code"
	responseTypeCode       = "code"
	tokenTypeBearer        = "Bearer"
	audience               = "resource-server"

	codeTTL        = 2 * time.Minute // authorization codes are very short-lived
	accessTokenTTL = time.Hour
)

// Config is the dependency-injected configuration for a Server.
type Config struct {
	Issuer    string            // e.g. "http://localhost:9000"
	JWTSecret []byte            // shared with the resource server out of band
	Clients   map[string]Client // pre-registered clients, keyed by client_id
}

// Server holds the auth server's configuration and state. Handlers are methods
// on it, so they read config from the struct instead of package globals.
type Server struct {
	issuer    string
	jwtSecret []byte
	clients   map[string]Client
	codes     *codeStore
}

// New builds a Server from the given config.
func New(cfg Config) *Server {
	return &Server{
		issuer:    cfg.Issuer,
		jwtSecret: cfg.JWTSecret,
		clients:   cfg.Clients,
		codes:     newCodeStore(),
	}
}

// Routes returns the HTTP handler exposing all auth-server endpoints.
func (s *Server) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/authorize", s.handleAuthorize)
	mux.HandleFunc("/approve", s.handleApprove)
	mux.HandleFunc("/token", s.handleToken)
	return mux
}

// handleAuthorize validates the request and renders the consent screen.
func (s *Server) handleAuthorize(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	clientID := q.Get("client_id")
	redirectURI := q.Get("redirect_uri")
	scope := q.Get("scope")
	state := q.Get("state")

	if q.Get("response_type") != responseTypeCode {
		http.Error(w, "unsupported response_type", http.StatusBadRequest)
		return
	}

	client, ok := s.clients[clientID]
	if !ok {
		http.Error(w, "unknown client_id", http.StatusBadRequest)
		return
	}
	// Exact match only — otherwise an attacker could redirect the code elsewhere.
	if redirectURI != client.RedirectURI {
		http.Error(w, "redirect_uri mismatch", http.StatusBadRequest)
		return
	}

	// Params are embedded as hidden fields so they survive the POST to /approve,
	// which is a fresh request with no query string of its own.
	w.Header().Set("Content-Type", "text/html")
	fmt.Fprintf(w, consentPage, client.Name, scope, clientID, redirectURI, scope, state)
}

const consentPage = `<!doctype html>
<h2>%s wants to access: %s</h2>
<form method="POST" action="/approve">
	<input type="hidden" name="client_id"    value="%s">
	<input type="hidden" name="redirect_uri" value="%s">
	<input type="hidden" name="scope"        value="%s">
	<input type="hidden" name="state"        value="%s">
	<button type="submit" name="decision" value="allow">Allow</button>
	<button type="submit" name="decision" value="deny">Deny</button>
</form>`

// handleApprove records the user's decision. On Allow it mints a short-lived,
// single-use authorization code and redirects back to the client.
func (s *Server) handleApprove(w http.ResponseWriter, r *http.Request) {
	decision := r.FormValue("decision")
	clientID := r.FormValue("client_id")
	redirectURI := r.FormValue("redirect_uri")
	scope := r.FormValue("scope")
	state := r.FormValue("state")

	if decision != "allow" {
		redirectBack(w, r, redirectURI, url.Values{
			"error": {"access_denied"},
			"state": {state},
		})
		return
	}

	code := generateCode()
	s.codes.save(code, AuthCode{
		ClientID:  clientID,
		Scope:     scope,
		ExpiresAt: time.Now().Add(codeTTL),
	})
	redirectBack(w, r, redirectURI, url.Values{
		"code":  {code},
		"state": {state},
	})
}

// handleToken is the back channel: the client exchanges its code and secret for
// a signed JWT. Runs server-to-server, so the secret never touches the browser.
func (s *Server) handleToken(w http.ResponseWriter, r *http.Request) {
	if r.FormValue("grant_type") != grantAuthorizationCode {
		http.Error(w, "unsupported_grant_type", http.StatusBadRequest)
		return
	}

	clientID := r.FormValue("client_id")
	clientSecret := r.FormValue("client_secret")
	code := r.FormValue("code")

	// take() looks up AND consumes the code — single-use enforced here.
	authCode, ok := s.codes.take(code)
	if !ok {
		http.Error(w, "invalid_grant: unknown code", http.StatusBadRequest)
		return
	}
	if time.Now().After(authCode.ExpiresAt) {
		http.Error(w, "invalid_grant: code expired", http.StatusBadRequest)
		return
	}
	if authCode.ClientID != clientID {
		http.Error(w, "invalid_grant: client mismatch", http.StatusBadRequest)
		return
	}

	client, ok := s.clients[clientID]
	if !ok || client.Secret != clientSecret {
		http.Error(w, "invalid_client", http.StatusUnauthorized)
		return
	}

	signed, err := s.mintAccessToken("user-42", authCode.Scope)
	if err != nil {
		http.Error(w, "could not sign token", http.StatusInternalServerError)
		return
	}

	writeJSON(w, map[string]any{
		"access_token": signed,
		"token_type":   tokenTypeBearer,
		"expires_in":   int(accessTokenTTL.Seconds()),
	})
}

func redirectBack(w http.ResponseWriter, r *http.Request, redirectURI string, params url.Values) {
	http.Redirect(w, r, redirectURI+"?"+params.Encode(), http.StatusFound)
}

func writeJSON(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(v); err != nil {
		log.Printf("failed to encode response: %v", err)
	}
}
