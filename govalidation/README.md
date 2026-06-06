# Layered Error Handling in Go

A small, runnable example of a layered error-handling pattern for Go HTTP services,
built with [Echo](https://echo.labstack.com/) and
[go-playground/validator](https://github.com/go-playground/validator).

The idea: **every layer returns one shared error type (`AppError`)**, and **one central
handler** turns it into the right HTTP status and a clean JSON body. Validation, the
repository, and the service all speak the same error language — so error reporting stays
consistent across the whole project.

Companion code for the blog post *"One Error Type to Rule Them All: Layered Error Handling in Go."*

## Layout

```
apperr/         the shared error vocabulary + AppError type
  code.go         Code constants and their HTTP status mapping
  apperr.go       AppError, FieldError, New/Wrap, Error/Unwrap
validation/     translates validator errors into a single AppError
user/           the domain, split by responsibility
  model.go        the User struct + validate/json tags
  repository.go   storage (interface + in-memory impl); source of NOT_FOUND / CONFLICT
  service.go      business logic; takes context.Context
  handler.go      HTTP layer (Echo); binds, validates, calls the service
main.go         wiring + the central error handler
```

The dependency direction is one-way: `handler → service → repository`, and every layer
returns `*apperr.AppError` on failure.

## Run

```bash
go run .
# server starts on :8000
```

## Try it

**Create a valid user → 201**

```bash
curl -s -X POST localhost:8000/users \
  -H 'Content-Type: application/json' \
  -d '{"name":"John","email":"John@Example.com","age":30}'
```
```json
{"name":"John","email":"john@example.com","age":30}
```

**Invalid input → 400 with per-field detail** (born in the validation layer)

```bash
curl -s -X POST localhost:8000/users \
  -H 'Content-Type: application/json' \
  -d '{"name":"John","email":"not-an-email","age":999}'
```
```json
{
  "code": "VALIDATION_FAILED",
  "message": "validation failed",
  "fields": [
    {"field":"email","message":"must be a valid email address"},
    {"field":"age","message":"must be 130 or less"}
  ]
}
```

**Duplicate email → 409** (born in the repository)

```bash
curl -s -X POST localhost:8000/users \
  -H 'Content-Type: application/json' \
  -d '{"name":"John","email":"john@example.com","age":40}'
```
```json
{"code":"CONFLICT","message":"email already in use"}
```

**Fetch a missing user → 404** (born in the repository)

```bash
curl -s localhost:8000/users/ghost@example.com
```
```json
{"code":"NOT_FOUND","message":"user not found"}
```

Notice every error — whatever layer it came from — is rendered the same way by the single
`errorHandler` in `main.go`, which asks the error's `Code` for its HTTP status.

## Test

```bash
go test ./...
```
