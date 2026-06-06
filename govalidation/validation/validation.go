package validation

import (
	"github.com/go-playground/validator/v10"
	"govalidation/apperr"
	"reflect"
	"strings"
)

var validate = validator.New()

func init() {
	validate.RegisterTagNameFunc(func(fld reflect.StructField) string {
		name := strings.SplitN(fld.Tag.Get("json"), ",", 2)[0]
		if name == "-" {
			return ""
		}
		return name
	})
}

func Struct(s any) *apperr.AppError {
	err := validate.Struct(s)

	if err == nil {
		return nil
	}

	var fields []apperr.FieldError

	for _, e := range err.(validator.ValidationErrors) {
		fields = append(fields, apperr.FieldError{
			Field:   e.Field(),
			Message: messageForError(e),
		})
	}

	return &apperr.AppError{
		Code:    apperr.CodeValidation,
		Message: "validation failed",
		Fields:  fields,
	}
}

// helper function to handle human readable message

func messageForError(e validator.FieldError) string {
	switch e.Tag() {
	case "required":
		return "this field is required"
	case "email":
		return "must be a valid email address"
	case "gte":
		return "must be " + e.Param() + " or greater"
	case "lte":
		return "must be " + e.Param() + " or less"
	default:
		return "is invalid"
	}
}
