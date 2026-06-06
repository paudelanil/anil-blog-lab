package apperr

import "net/http"

// Code is a stable, machine-readable identifier for a category of error.
//
// Rules of thumb:
//   - The string value is part of your API contract. Clients, logs, and tests
//     match on it. Reword the human message freely, but never change a Code's
//     string once shipped.
//   - Codes are coarse categories, not one-per-bug. "VALIDATION_FAILED" covers
//     every bad-input case; the per-field details live elsewhere (Step 3).
type Code string

const (
	CodeValidation   Code = "VALIDATION_FAILED" // input failed validation rules
	CodeNotFound     Code = "NOT_FOUND"         // a requested resource does not exist
	CodeConflict     Code = "CONFLICT"          // e.g. duplicate email on create
	CodeUnauthorized Code = "UNAUTHORIZED"      // not authenticated
	CodeForbidden    Code = "FORBIDDEN"         // authenticated, but not allowed
	CodeInternal     Code = "INTERNAL"          // unexpected; a bug or downstream failure
)

// HTTPStatus maps a Code to the HTTP status the handler should return.
//
// Keeping this mapping next to the codes means the handler never hard-codes
// status numbers — it just asks the code. Unknown codes default to 500 so a
// forgotten mapping fails safe (server error) rather than silently 200-ing.
func (c Code) HTTPStatus() int {
	switch c {
	case CodeValidation:
		return http.StatusBadRequest // 400
	case CodeNotFound:
		return http.StatusNotFound // 404
	case CodeConflict:
		return http.StatusConflict // 409
	case CodeUnauthorized:
		return http.StatusUnauthorized // 401
	case CodeForbidden:
		return http.StatusForbidden // 403
	case CodeInternal:
		return http.StatusInternalServerError // 500
	default:
		return http.StatusInternalServerError // 500
	}
}
