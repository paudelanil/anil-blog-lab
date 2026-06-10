package auth

import (
	"crypto/rand"
	"encoding/base64"
	"time"

	"github.com/golang-jwt/jwt/v5"
)

// generateCode returns an unguessable, URL-safe authorization code.
func generateCode() string {
	b := make([]byte, 32)
	rand.Read(b) // crypto/rand: does not fail on supported platforms
	return base64.RawURLEncoding.EncodeToString(b)
}

// mintAccessToken builds and signs a JWT access token for the given subject and
// scope. `sub` is the resource owner; this demo fakes one since there is no login.
func (s *Server) mintAccessToken(sub, scope string) (string, error) {
	now := time.Now()
	claims := jwt.MapClaims{
		"sub":   sub,
		"scope": scope,
		"iss":   s.issuer,
		"aud":   audience,
		"iat":   now.Unix(),
		"exp":   now.Add(accessTokenTTL).Unix(),
	}
	return jwt.NewWithClaims(jwt.SigningMethodHS256, claims).SignedString(s.jwtSecret)
}
