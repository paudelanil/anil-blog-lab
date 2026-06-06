package user

import (
	"context"
	"govalidation/apperr"
)

type IRepository interface {
	Create(ctx context.Context, u User) error
	GetByEmail(ctx context.Context, email string) (User, error)
}

// implement memoRepo

type memoryRepo struct {
	users map[string]User //keyed by email
}

func NewMemoryRepo() IRepository {
	return &memoryRepo{users: make(map[string]User)}
}

func (r *memoryRepo) Create(ctx context.Context, u User) error {
	if _, exists := r.users[u.Email]; exists {
		return apperr.New(apperr.CodeConflict, "email already in use")
	}

	r.users[u.Email] = u
	return nil
}

func (r *memoryRepo) GetByEmail(ctx context.Context, email string) (User, error) {

	user, ok := r.users[email]

	if !ok {
		return User{}, apperr.New(apperr.CodeNotFound, "user not found")
	}

	return user, nil

}
