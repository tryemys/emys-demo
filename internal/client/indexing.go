package client

import (
	"context"
	"fmt"

	"github.com/tryemys/emys-demo/internal/domain/models"
	"github.com/tryemys/emys/v2/pkg/document"
	"github.com/tryemys/emys/v2/pkg/fts"
)

func indexDocument(ctx context.Context, service *fts.Service, doc models.Document) error {
	if service == nil {
		return fmt.Errorf("nil service")
	}
	fields := make(map[string]document.FieldData, 3)
	if doc.Title != "" {
		fields["title"] = document.FieldData{Text: doc.Title}
	}
	if doc.Abstract != "" {
		fields["abstract"] = document.FieldData{Text: doc.Abstract}
	}
	if doc.Extract != "" {
		fields["extract"] = document.FieldData{Text: doc.Extract}
	}
	if len(fields) == 0 {
		return nil
	}
	return service.Index(ctx, document.Document{
		ID:     document.ID(doc.ID),
		Fields: fields,
	})
}
