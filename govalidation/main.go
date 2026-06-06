package main

import (
	"errors"
	"net/http"

	"github.com/labstack/echo/v4"
	"govalidation/apperr"
	"govalidation/user"
)

func errorHandler(err error, c echo.Context) {
	if c.Response().Committed {
		return
	}

	var appErr *apperr.AppError

	if errors.As(err, &appErr) {
		_ = c.JSON(appErr.Code.HTTPStatus(), appErr)
		return
	}

	_ = c.JSON(http.StatusInternalServerError, apperr.New(apperr.CodeInternal, "something went wrong"))

}

func main() {

	e := echo.New()
	e.HTTPErrorHandler = errorHandler

	//wiring
	repo := user.NewMemoryRepo()
	svc := user.NewService(repo)

	h := user.NewHandler(svc)

	h.RegisterRoutes(e)

	e.GET("/health", func(c echo.Context) error {
		return c.String(http.StatusOK, "ok")
	})

	e.Logger.Fatal(e.Start(":8000"))

}
