package user

import (
	"net/http"

	"github.com/labstack/echo/v4"
	"govalidation/apperr"
	"govalidation/validation"
)

type Handler struct {
	svc *Service
}

func NewHandler(svc *Service) *Handler {
	return &Handler{svc}
}

func (h *Handler) Create(c echo.Context) error {
	var u User
	ctx := c.Request().Context()
	if err := c.Bind(&u); err != nil {
		return apperr.New(apperr.CodeValidation, "invalid request body")
	}
	if appErr := validation.Struct(u); appErr != nil {
		return appErr
	}

	user, err := h.svc.Register(ctx, u)
	if err != nil {
		return err
	}

	return c.JSON(http.StatusCreated, user)
}

func (h *Handler) GetByEmail(c echo.Context) error {
	ctx := c.Request().Context()
	email := c.Param("email")

	u, err := h.svc.Get(ctx, email)

	if err != nil {
		return err
	}
	return c.JSON(http.StatusOK, u)
}

func (h *Handler) RegisterRoutes(e *echo.Echo) {
	e.POST("/users", h.Create)
	e.GET("/users/:email", h.GetByEmail)

}
