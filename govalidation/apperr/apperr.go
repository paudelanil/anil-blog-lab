package apperr

// import "fmt"

type FieldError struct {
	Field   string `json:"field"`
	Message string `json:"message"`
}
type AppError struct {
	Code    Code         `json:"code"`
	Message string       `json:"message"`
	Err     error        `json:"-"`
	Fields  []FieldError `json:"fields,omitempty"`
}

func (e *AppError) Error() string {
	return string(e.Code) + ":" + e.Message
}

func (e *AppError) Unwrap() error {
	return e.Err

}

func New(code Code, message string) *AppError {
	return &AppError{Code: code, Message: message}
}

func Wrap(code Code, message string, err error) *AppError {
	return &AppError{Code: code, Message: message, Err: err}
}
