package user

import (
	"context"
	"strings"
)

type Service struct {
	repo IRepository
}

func NewService(repo IRepository) *Service {
	return &Service{repo: repo}
}

func (s *Service) Register(ctx context.Context, u User) (User, error) {
	u.Email = strings.ToLower(u.Email)
	return u, s.repo.Create(ctx, u)

}

func (s *Service) Get(ctx context.Context, email string) (User, error) {

	emailNorm := strings.ToLower(email)
	return s.repo.GetByEmail(ctx, emailNorm)
}
