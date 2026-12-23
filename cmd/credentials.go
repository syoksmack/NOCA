// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"time"

	"github.com/NVIDIA/NOCA/internal/credentials"
	"github.com/NVIDIA/NOCA/internal/managedgateway"
	"github.com/NVIDIA/NOCA/internal/vm"
	"github.com/spf13/cobra"
	"go.yaml.in/yaml/v3"
)

func init() {
	command := &cobra.Command{Use: "credentials", Short: "Manage Linux saved credentials and explicit migration"}
	var root string
	command.PersistentFlags().StringVar(&root, "root", credentials.DefaultRoot(), "Credential metadata root (never contains plaintext secrets)")
	store := func() *credentials.Store { return &credentials.Store{Root: root} }
	configure := newCredentialConfigureCommand(store)
	command.AddCommand(configure)
	command.AddCommand(&cobra.Command{Use: "doctor", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		current := store()
		cfg, err := current.Configuration()
		if err != nil {
			return writeCredentialDiagnosis(cmd, "", err)
		}
		if err := current.Probe(cmd.Context()); err != nil {
			return writeCredentialDiagnosis(cmd, cfg.Backend, err)
		}
		_, err = fmt.Fprintln(cmd.OutOrStdout(), `{"status":"ready"}`)
		return err
	}})
	put := newCredentialPutCommand(store)
	command.AddCommand(put)
	read := newCredentialReadCommand(store)
	command.AddCommand(read)
	remove := newCredentialRemoveCommand(store)
	command.AddCommand(remove)
	retire := newCredentialRetireCommand(store)
	command.AddCommand(retire)
	command.AddCommand(&cobra.Command{Use: "generations", Short: "List non-secret recovery records, including interrupted writes", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		entries, err := store().Generations()
		if err != nil {
			return err
		}
		return json.NewEncoder(cmd.OutOrStdout()).Encode(entries)
	}})
	migrate := newCredentialMigrateCommand(store)
	command.AddCommand(migrate)
	inspect := newCredentialInspectCommand(store)
	command.AddCommand(inspect)
	command.AddCommand(&cobra.Command{Use: "prepare-gateway", Short: "Restore protected gateway runtime keys before service start", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		path, _ := cmd.Flags().GetString("manifest")
		return prepareGatewayCredentials(cmd.Context(), store(), path, false)
	}})
	for _, child := range command.Commands() {
		if child.Name() == "prepare-gateway" {
			child.Flags().String("manifest", "", "Owned gateway manifest path")
		}
	}
	rootCmd.AddCommand(command)
}

// writeCredentialDiagnosis gives safe, host-specific recovery guidance without
// exposing backend output, which may contain sensitive implementation details.
func writeCredentialDiagnosis(cmd *cobra.Command, backend string, cause error) error {
	reason, next := "The credential backend check failed.", "Run noca credentials configure --backend secret-service or --backend systemd, then retry."
	switch {
	case backend == "" && errors.Is(cause, credentials.ErrMissing):
		reason, next = "No credential store is configured.", "Run noca credentials configure --backend secret-service (desktop session) or --backend systemd (supported headless host)."
	case backend == "secret-service" && os.Getenv("DBUS_SESSION_BUS_ADDRESS") == "":
		reason, next = "DBUS_SESSION_BUS_ADDRESS is missing, so NOCA cannot reach the user keyring.", "Run NOCA from the logged-in desktop user's session. For a headless host, configure the systemd backend if systemd-creds --user is supported."
	case backend == "secret-service" && errors.Is(cause, credentials.ErrMissing):
		reason, next = "Secret Service has no default collection.", "Create a default collection in your desktop keyring settings, unlock it, then rerun noca credentials doctor."
	case backend == "secret-service" && errors.Is(cause, credentials.ErrLocked):
		reason, next = "The default Secret Service collection is locked.", "Unlock the default keyring in the desktop session, then rerun noca credentials doctor."
	case backend == "secret-service" && errors.Is(cause, credentials.ErrUnavailable):
		reason, next = "The Secret Service is unavailable on the user session bus.", "Start or sign in to a desktop session with a Secret Service provider, then retry. On a headless host, use the systemd backend if supported."
	case errors.Is(cause, credentials.ErrDenied):
		reason, next = "The credential backend denied access.", "Run NOCA as the account that owns the credential store and keyring; do not use sudo."
	case errors.Is(cause, credentials.ErrCorrupt):
		reason, next = "Credential store data failed validation.", "Inspect the credential store with noca credentials inspect before changing or migrating it."
	case backend == "systemd" && os.Geteuid() != 0:
		if version, ok := systemdCredentialVersion(); !ok {
			reason, next = "systemd-creds is missing or its version could not be read.", "Install a systemd version that supports systemd-creds --user (version 256 or newer), then rerun noca credentials doctor."
		} else if version < 256 {
			reason, next = fmt.Sprintf("systemd %d does not support user-scoped systemd-creds; NOCA needs version 256 or newer.", version), "Upgrade systemd to version 256 or newer, or use the Secret Service backend from an unlocked desktop session."
		} else {
			reason, next = "systemd-creds --user is present, but its encryption/decryption check failed.", "Check that this account has a working systemd user manager and OS-managed credential keys, then rerun noca credentials doctor."
		}
	}
	if backend == "" {
		backend = "unconfigured"
	}
	if err := json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]string{"status": "error", "backend": backend, "reason": reason, "next_step": next}); err != nil {
		return err
	}
	return errors.New(reason + " " + next)
}

// systemdCredentialVersion returns the major version from systemd-creds output.
func systemdCredentialVersion() (int, bool) {
	path, err := exec.LookPath("systemd-creds")
	if err != nil {
		return 0, false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	output, err := exec.CommandContext(ctx, path, "--version").Output()
	if err != nil {
		return 0, false
	}
	version, err := parseSystemdCredentialVersion(output)
	return version, err == nil
}

func parseSystemdCredentialVersion(output []byte) (int, error) {
	var version int
	if _, err := fmt.Fscanf(bytes.NewReader(output), "systemd %d", &version); err != nil || version < 1 {
		return 0, errors.New("invalid systemd version")
	}
	return version, nil
}

func migrateOwnedCredentials(ctx context.Context, store *credentials.Store, agentConfig string) error {
	if err := credentials.MigrateOwned(ctx, store, agentConfig); err != nil {
		return err
	}
	manifest := filepath.Join(store.Root, "openshell", "gateway", "manifest.yaml")
	if _, err := os.Lstat(manifest); os.IsNotExist(err) {
		return nil
	}
	return prepareGatewayCredentials(ctx, store, manifest, true)
}

func prepareGatewayCredentials(ctx context.Context, store *credentials.Store, path string, migrate bool) error {
	if path == "" {
		return credentials.ErrDenied
	}
	raw, err := credentials.ReadPrivate(path, false)
	if err != nil {
		return err
	}
	var manifest managedgateway.Manifest
	if yaml.Unmarshal(raw, &manifest) != nil {
		return credentials.ErrCorrupt
	}
	expected := filepath.Join(store.Root, "openshell", "gateway")
	if filepath.Clean(manifest.TLSDir) != filepath.Join(expected, "tls") || filepath.Clean(manifest.JWTDir) != filepath.Join(expected, "jwt") {
		return credentials.ErrDenied
	}
	if err := managedgateway.SecureCredentialFiles(ctx, manifest, store); err != nil {
		return err
	}
	return managedgateway.PrepareRegistration(ctx, manifest, store, migrate)
}

func newCredentialConfigureCommand(store func() *credentials.Store) *cobra.Command {
	configure := &cobra.Command{Use: "configure", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		backend, _ := cmd.Flags().GetString("backend")
		cfg, err := store().Configure(cmd.Context(), backend)
		if err != nil {
			return err
		}
		return json.NewEncoder(cmd.OutOrStdout()).Encode(cfg)
	}}
	configure.Flags().String("backend", "secret-service", "secret-service or systemd; existing stores cannot be silently switched")
	return configure
}

func newCredentialPutCommand(store func() *credentials.Store) *cobra.Command {
	put := &cobra.Command{Use: "put", Short: "Read a secret from stdin; print only its new reference", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		family, _ := cmd.Flags().GetString("family")
		resource, _ := cmd.Flags().GetString("resource")
		value, err := io.ReadAll(io.LimitReader(cmd.InOrStdin(), credentials.MaxBytes+3))
		if err != nil {
			return errors.New("credential_input_failed")
		}
		if bytes.HasSuffix(value, []byte("\n")) {
			value = bytes.TrimSuffix(value, []byte("\n"))
			value = bytes.TrimSuffix(value, []byte("\r"))
		}
		ref, err := store().Create(cmd.Context(), family, resource, value)
		if err != nil {
			return err
		}
		return json.NewEncoder(cmd.OutOrStdout()).Encode(map[string]string{"reference": ref})
	}}
	put.Flags().String("family", "provider", "Credential family")
	put.Flags().String("resource", "", "Stable resource ID")
	_ = put.MarkFlagRequired("resource")
	return put
}

func newCredentialReadCommand(store func() *credentials.Store) *cobra.Command {
	read := &cobra.Command{Use: "read <reference>", Short: "Explicitly reveal a saved credential to stdout", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		raw, _ := cmd.Flags().GetBool("raw")
		if !raw {
			return errors.New("credential read reveals secrets; --raw is required")
		}
		value, err := store().Read(cmd.Context(), args[0])
		if err != nil {
			return err
		}
		_, err = cmd.OutOrStdout().Write(value)
		return err
	}}
	read.Flags().Bool("raw", false, "Reveal raw secret bytes; intended for an explicit reveal or a trusted process pipe")
	return read
}

func newCredentialRemoveCommand(store func() *credentials.Store) *cobra.Command {
	remove := &cobra.Command{Use: "delete <reference>", Short: "Retire a generation after updating its consumers", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		force, _ := cmd.Flags().GetBool("force")
		if !force {
			owners, err := credentials.Owners(store().Root, args[0])
			if err != nil {
				return err
			}
			if len(owners) != 0 {
				return errors.New("credential_in_use: update its consumers before retirement")
			}
		}
		return store().Delete(cmd.Context(), args[0])
	}}
	remove.Flags().Bool("force", false, "Explicitly retire despite local references; caller must first retire external and remote consumers")
	return remove
}

func newCredentialRetireCommand(store func() *credentials.Store) *cobra.Command {
	retire := &cobra.Command{Use: "retire-service-tokens <vm>", Short: "Remove previous remote service token verifiers after clients are updated", Args: cobra.ExactArgs(1), RunE: func(cmd *cobra.Command, args []string) error {
		updated, _ := cmd.Flags().GetBool("clients-updated")
		if !updated {
			return errors.New("update and verify dependent clients, then pass --clients-updated to retire their previous tokens")
		}
		vms := vm.NewFileStore(filepath.Join(store().Root, "vms.yaml"))
		vms.Secrets = store()
		record, err := vms.Get(args[0])
		if err != nil {
			return err
		}
		platform := record.ServicePlatform
		if platform == "" {
			platform = record.OS
		}
		return vm.NewRemoteServiceInstaller().RetireServiceAuth(cmd.Context(), vm.ServiceLifecycleOptions{SecureCredentials: true, Platform: platform, ServiceAuthToken: record.ServiceAuthToken, Connection: vm.SSHConnectionInfo{Local: record.Kind == vm.KindLocal, Host: record.Address, Port: record.Port, Username: record.Username, Password: record.Password}})
	}}
	retire.Flags().Bool("clients-updated", false, "Confirm dependent clients have been updated and verified with the active token")
	return retire
}

func newCredentialMigrateCommand(store func() *credentials.Store) *cobra.Command {
	migrate := &cobra.Command{Use: "migrate", Short: "Migrate known application credentials with verified encrypted recovery copies", Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		dry, _ := cmd.Flags().GetBool("dry-run")
		agentConfig, _ := cmd.Flags().GetString("agent-config")
		if dry {
			return credentials.Inspect(cmd.OutOrStdout(), store().Root, agentConfig)
		}
		if err := store().Probe(cmd.Context()); err != nil {
			return err
		}
		vms := vm.NewFileStore(filepath.Join(store().Root, "vms.yaml"))
		vms.Secrets = store()
		if err := vms.MigrateCredentials(cmd.Context()); err != nil {
			return err
		}
		if err := migrateOwnedCredentials(cmd.Context(), store(), agentConfig); err != nil {
			return err
		}
		return credentials.Inspect(cmd.OutOrStdout(), store().Root, agentConfig)
	}}
	migrate.Flags().Bool("dry-run", false, "Inspect known credential sources without revealing values or changing files")
	migrate.Flags().String("agent-config", "", "Explicit agent TOML to migrate; no arbitrary file discovery")
	return migrate
}

func newCredentialInspectCommand(store func() *credentials.Store) *cobra.Command {
	inspect := &cobra.Command{Use: "inspect", Aliases: []string{"migration-status"}, Args: cobra.NoArgs, RunE: func(cmd *cobra.Command, _ []string) error {
		agentConfig, _ := cmd.Flags().GetString("agent-config")
		return credentials.Inspect(cmd.OutOrStdout(), store().Root, agentConfig)
	}}
	inspect.Flags().String("agent-config", "", "Explicit agent TOML to inspect")
	return inspect
}
