// Package resource implements the OAuth 2.0 Resource Server: a protected API
// that verifies JWT access tokens locally (no call back to the auth server).
package resource

import (
	"fmt"
	"net/http"
	"slices"
	"strings"

	"github.com/golang-jwt/jwt/v5"
)

const requiredScope = "read:photos"

// Config is the dependency-injected configuration for a Server.
type Config struct {
	JWTSecret []byte // must match the auth server's signing secret (shared out of band)
}

// Server holds the resource server's configuration. Handlers are methods on it.
type Server struct {
	jwtSecret []byte
}

func New(cfg Config) *Server {
	return &Server{jwtSecret: cfg.JWTSecret}
}

// Routes returns the HTTP handler exposing the protected API.
func (s *Server) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/photos", s.handlePhotos)
	return mux
}

func (s *Server) handlePhotos(w http.ResponseWriter, r *http.Request) {
	claims, err := s.authenticate(r)
	if err != nil {
		http.Error(w, err.Error(), http.StatusUnauthorized)
		return
	}

	scope, _ := claims["scope"].(string)
	if !hasScope(scope, requiredScope) {
		http.Error(w, "insufficient_scope", http.StatusForbidden)
		return
	}

	sub, _ := claims["sub"].(string)
	w.Header().Set("Content-Type", "text/html")
	fmt.Fprintf(w, "📷 Protected photos for user %s: [beach.jpg, cat.jpg, sunset.jpg]", sub)
}

// authenticate extracts the bearer token, verifies its signature against the
// shared secret, and returns its claims. Any failure is an error.
func (s *Server) authenticate(r *http.Request) (jwt.MapClaims, error) {
	tokenString, ok := strings.CutPrefix(r.Header.Get("Authorization"), "Bearer ")
	if !ok {
		return nil, fmt.Errorf("missing bearer token")
	}

	token, err := jwt.Parse(tokenString, func(t *jwt.Token) (any, error) {
		// SECURITY: pin the algorithm to HMAC, or an attacker could forge a
		// token with a different (or "none") alg and bypass verification.
		if _, ok := t.Method.(*jwt.SigningMethodHMAC); !ok {
			return nil, fmt.Errorf("unexpected signing method: %v", t.Header["alg"])
		}
		return s.jwtSecret, nil
	})
	if err != nil || !token.Valid {
		return nil, fmt.Errorf("invalid token")
	}

	claims, ok := token.Claims.(jwt.MapClaims)
	if !ok {
		return nil, fmt.Errorf("invalid claims")
	}
	return claims, nil
}

// hasScope reports whether the space-separated scope string grants want.
func hasScope(scopes, want string) bool {
	return slices.Contains(strings.Fields(scopes), want)
}
