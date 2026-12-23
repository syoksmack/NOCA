// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/NVIDIA/NOCA/internal/credentials"
	"github.com/NVIDIA/NOCA/internal/router"
	"github.com/spf13/cobra"
)

type putBackend struct{ value []byte }

func (*putBackend) Probe(context.Context) error { return nil }
func (b *putBackend) Create(_ context.Context, _ string, value []byte) error {
	b.value = append([]byte(nil), value...)
	return nil
}

func TestCredentialDiagnosisExplainsLockedSecretService(t *testing.T) {
	t.Setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/tmp/test-bus")
	command := &cobra.Command{}
	var output bytes.Buffer
	command.SetOut(&output)
	err := writeCredentialDiagnosis(command, "secret-service", credentials.ErrLocked)
	if err == nil || !strings.Contains(err.Error(), "Unlock the default keyring") {
		t.Fatalf("unexpected diagnosis error: %v", err)
	}
	var report map[string]string
	if json.Unmarshal(output.Bytes(), &report) != nil || report["status"] != "error" || !strings.Contains(report["reason"], "locked") {
		t.Fatalf("unexpected diagnosis report: %s", output.String())
	}
}

func TestCredentialDiagnosisIdentifiesMissingSessionBus(t *testing.T) {
	t.Setenv("DBUS_SESSION_BUS_ADDRESS", "")
	command := &cobra.Command{}
	var output bytes.Buffer
	command.SetOut(&output)
	_ = writeCredentialDiagnosis(command, "secret-service", credentials.ErrUnavailable)
	if !strings.Contains(output.String(), "DBUS_SESSION_BUS_ADDRESS is missing") {
		t.Fatalf("missing session bus was not explained: %s", output.String())
	}
}

func TestCredentialDiagnosisDistinguishesMissingDefaultCollection(t *testing.T) {
	t.Setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/tmp/test-bus")
	command := &cobra.Command{}
	var output bytes.Buffer
	command.SetOut(&output)
	_ = writeCredentialDiagnosis(command, "secret-service", credentials.ErrMissing)
	if !strings.Contains(output.String(), "Secret Service has no default collection") {
		t.Fatalf("missing collection was not explained: %s", output.String())
	}
}

func TestSystemdCredentialVersionParsing(t *testing.T) {
	for _, sample := range []struct {
		output string
		want   int
	}{
		{"systemd 256 (256.1-1)", 256},
		{"systemd 255 (255.4-1ubuntu8)", 255},
	} {
		version, err := parseSystemdCredentialVersion([]byte(sample.output))
		if err != nil || version != sample.want {
			t.Fatalf("parse %q = %d, %v", sample.output, version, err)
		}
	}
	if _, err := parseSystemdCredentialVersion([]byte("unexpected output")); err == nil {
		t.Fatal("invalid systemd version output accepted")
	}
}
func (b *putBackend) Read(context.Context, string) ([]byte, error) { return b.value, nil }
func (*putBackend) Delete(context.Context, string) error           { return nil }

func TestCredentialPutNormalizesOnlyOneLineEnding(t *testing.T) {
	for _, tt := range []struct{ name, input, want string }{
		{"LF", " secret \n", " secret "}, {"CRLF", "secret\r\n", "secret"},
		{"binary", "\x00secret\r", "\x00secret\r"}, {"one newline", "secret\n\n", "secret\n"},
		{"size limit", strings.Repeat("s", credentials.MaxBytes) + "\r\n", strings.Repeat("s", credentials.MaxBytes)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			backend := &putBackend{}
			store := &credentials.Store{Root: t.TempDir(), Backend: backend}
			command := newCredentialPutCommand(func() *credentials.Store { return store })
			command.SetIn(strings.NewReader(tt.input))
			var output bytes.Buffer
			command.SetOut(&output)
			command.SetArgs([]string{"--resource", "test"})
			if err := command.Execute(); err != nil {
				t.Fatal(err)
			}
			if string(backend.value) != tt.want {
				t.Fatal("input bytes changed unexpectedly")
			}
			var result map[string]string
			if err := json.Unmarshal(output.Bytes(), &result); err != nil || !credentials.ValidReference(result["reference"]) {
				t.Fatal("missing reference", err)
			}
		})
	}
}

func TestCredentialPutRequiresResourceBeforeReading(t *testing.T) {
	command := newCredentialPutCommand(func() *credentials.Store { t.Fatal("store should not be used"); return nil })
	command.SetArgs(nil)
	command.SetOut(&bytes.Buffer{})
	command.SetErr(&bytes.Buffer{})
	if err := command.Execute(); err == nil || !strings.Contains(err.Error(), "resource") {
		t.Fatal(err)
	}
}

func TestProviderReferenceStatusAndLabel(t *testing.T) {
	t.Setenv("NOCA_CREDENTIAL_ROOT", t.TempDir())
	ref := "ncu1:" + strings.Repeat("a", 32) + ":provider:" + strings.Repeat("b", 64) + ":" + strings.Repeat("c", 32)
	p := router.Provider{Type: "openai", APIKeyRef: ref}
	result := newProviderListJSON(router.Config{Providers: map[string]router.Provider{"test": p}})
	if result.Providers[0].KeyLabel != ref || result.Providers[0].Status != "missing" {
		t.Fatalf("reference status: %+v", result)
	}
	p.APIKeyEnv = "CONFLICT"
	if providerJSONStatus(p) != "error" {
		t.Fatal("conflict hidden")
	}
}
