// Package app implements the OAuth 2.0 Client (the "PhotoPrint" app). It drives
// the Authorization Code flow from the application's point of view: redirect the
// user to the auth server, receive the code on the callback, exchange it for a
// token over the back channel, then call the resource server with that token.
package app

import (
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sync"
)

const (
	scope            = "read:photos"
	responseTypeCode = "code"
	grantAuthCode    = "authorization_code"
)

// Config is the dependency-injected configuration for a Server.
type Config struct {
	ClientID     string
	ClientSecret string
	RedirectURI  string
	AuthServer   string // base URL of the authorization server
	ResourceAPI  string // base URL of the resource server
}

// Server is the client web app. It tracks the `state` values it has issued so
// it can reject forged callbacks (CSRF protection).
type Server struct {
	cfg    Config
	mu     sync.Mutex
	states map[string]bool
}

func New(cfg Config) *Server {
	return &Server{cfg: cfg, states: make(map[string]bool)}
}

// Routes returns the HTTP handler for the client app.
func (s *Server) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/", s.handleHome)
	mux.HandleFunc("/login", s.handleLogin)
	mux.HandleFunc("/callback", s.handleCallback)
	return mux
}

func (s *Server) handleHome(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/html")
	fmt.Fprint(w, `<!doctype html><h1>PhotoPrint</h1><a href="/login">📷 Connect your photos</a>`)
}

// handleLogin starts the flow: mint a state, then redirect to /authorize.
func (s *Server) handleLogin(w http.ResponseWriter, r *http.Request) {
	state := s.newState()

	params := url.Values{
		"response_type": {responseTypeCode},
		"client_id":     {s.cfg.ClientID},
		"redirect_uri":  {s.cfg.RedirectURI},
		"scope":         {scope},
		"state":         {state},
	}
	http.Redirect(w, r, s.cfg.AuthServer+"/authorize?"+params.Encode(), http.StatusFound)
}

// handleCallback receives ?code & ?state, verifies state, exchanges the code for
// a token, then fetches the protected data with it.
func (s *Server) handleCallback(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	state := q.Get("state")
	code := q.Get("code")

	if !s.consumeState(state) {
		http.Error(w, "invalid state", http.StatusBadRequest)
		return
	}
	if code == "" {
		fmt.Fprintf(w, "Authorization denied: %s", q.Get("error"))
		return
	}

	token, err := s.exchangeCodeForToken(code)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}
	photos, err := s.fetchPhotos(token)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadGateway)
		return
	}

	w.Header().Set("Content-Type", "text/html")
	fmt.Fprintf(w, "<h1>✅ Connected!</h1><p>%s</p>", photos)
}

// exchangeCodeForToken is the back-channel POST to /token. Runs server-to-server
// so the client_secret never travels through the browser.
func (s *Server) exchangeCodeForToken(code string) (string, error) {
	resp, err := http.PostForm(s.cfg.AuthServer+"/token", url.Values{
		"grant_type":    {grantAuthCode},
		"code":          {code},
		"client_id":     {s.cfg.ClientID},
		"client_secret": {s.cfg.ClientSecret},
		"redirect_uri":  {s.cfg.RedirectURI},
	})
	if err != nil {
		return "", fmt.Errorf("token request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("token endpoint returned %d: %s", resp.StatusCode, body)
	}

	var tokenResp struct {
		AccessToken string `json:"access_token"`
		TokenType   string `json:"token_type"`
		ExpiresIn   int    `json:"expires_in"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&tokenResp); err != nil {
		return "", fmt.Errorf("bad token response: %w", err)
	}
	return tokenResp.AccessToken, nil
}

// fetchPhotos calls the resource server with the access token.
func (s *Server) fetchPhotos(accessToken string) (string, error) {
	req, err := http.NewRequest(http.MethodGet, s.cfg.ResourceAPI+"/photos", nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("Authorization", "Bearer "+accessToken)

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("resource request failed: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("resource server returned %d: %s", resp.StatusCode, body)
	}
	return string(body), nil
}

// newState mints and remembers a random, URL-safe state value (CSRF guard).
func (s *Server) newState() string {
	b := make([]byte, 16)
	rand.Read(b)
	state := base64.RawURLEncoding.EncodeToString(b)

	s.mu.Lock()
	s.states[state] = true
	s.mu.Unlock()
	return state
}

// consumeState reports whether state was one we issued, and removes it (single-use).
func (s *Server) consumeState(state string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.states[state] {
		return false
	}
	delete(s.states, state)
	return true
}
