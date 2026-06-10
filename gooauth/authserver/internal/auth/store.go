package auth

import (
	"sync"
	"time"
)

// Client is a pre-registered OAuth client. Registration happens out of band,
// before any user shows up — which is what lets the server reject unknown
// clients and redirect_uri mismatches (the defense against open-redirect).
type Client struct {
	Name        string
	RedirectURI string
	Secret      string
}

// AuthCode is the metadata remembered for each issued authorization code. The
// code itself is an opaque random string; this is what it maps to.
type AuthCode struct {
	ClientID  string
	Scope     string
	ExpiresAt time.Time
}

// codeStore is an in-memory, concurrency-safe store of issued authorization
// codes. The HTTP server dispatches each request in its own goroutine, so the
// underlying map must be guarded by a mutex (a real server would use a DB/cache).
type codeStore struct {
	mu    sync.Mutex
	codes map[string]AuthCode
}

func newCodeStore() *codeStore {
	return &codeStore{codes: make(map[string]AuthCode)}
}

func (s *codeStore) save(code string, ac AuthCode) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.codes[code] = ac
}

// take returns the code's metadata and removes it — codes are single-use, so
// looking one up consumes it. ok is false if the code was unknown.
func (s *codeStore) take(code string) (AuthCode, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	ac, ok := s.codes[code]
	if ok {
		delete(s.codes, code)
	}
	return ac, ok
}
