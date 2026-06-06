package user

import (
	"context"
	"errors"
	"govalidation/apperr"
	"testing"
)

func TestMemoryRepo(t *testing.T) {
	repo := NewMemoryRepo()

	u := User{Name: "JOHN", Email: "john@example.com"}

	if err := repo.Create(context.Background(), u); err != nil {
		t.Fatalf("Create returened unexpected error : %v", err)

	}

	got, err := repo.GetByEmail(context.Background(), "john@example.com")

	if err != nil {
		t.Fatalf("GetByEmail returned unexpected error: %v", err)
	}

	if got.Email != u.Email {
		t.Errorf("got email %q, want %q", got.Email, u.Email)
	}
}

func TestMemoryRepo_CreateDuplicate_Conflict(t *testing.T) {
	repo := NewMemoryRepo()
	u := User{Name: "John", Email: "john@example.com", Age: 30}

	// first create should succeed
	if err := repo.Create(context.Background(), u); err != nil {
		t.Fatalf("first Create failed: %v", err)
	}

	// second create with same email should fail
	err := repo.Create(context.Background(), u)
	if err == nil {
		t.Fatalf("expected a conflict error, got nil")
	}

	// extract the *apperr.AppError to inspect its Code
	var appErr *apperr.AppError
	if !errors.As(err, &appErr) {
		t.Fatalf("expected *apperr.AppError, got %T", err)
	}

	// TODO (you write): assert appErr.Code == apperr.CodeConflict
	if appErr.Code != apperr.CodeConflict {
		t.Errorf("got code %q, want code %q", appErr.Code, apperr.CodeConflict)
	}
}
