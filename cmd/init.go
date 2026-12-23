// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/NVIDIA/NOCA/internal/config"
	"github.com/NVIDIA/NOCA/internal/credentials"
	"github.com/NVIDIA/NOCA/internal/router"
	"github.com/NVIDIA/NOCA/internal/sandbox"
	"github.com/NVIDIA/NOCA/internal/sandboxpkg"
	"github.com/NVIDIA/NOCA/internal/vm"
	"github.com/spf13/cobra"
	"golang.org/x/term"
)

const initStateVersion = 1

// initState stores resumable choices and references only; credential bytes live
// in the selected protected credential backend.
type initState struct {
	Version       int    `json:"version"`
	Provider      string `json:"provider,omitempty"`
	ProviderType  string `json:"provider_type,omitempty"`
	PlanningModel string `json:"planning_model,omitempty"`
	GeneralModel  string `json:"general_model,omitempty"`
	CredentialRef string `json:"credential_ref,omitempty"`
	Target        string `json:"target,omitempty"`
	TargetHost    string `json:"target_host,omitempty"`
	TargetUser    string `json:"target_user,omitempty"`
	TargetPort    int    `json:"target_port,omitempty"`
	Sandbox       string `json:"sandbox,omitempty"`
}

func init() {
	rootCmd.AddCommand(&cobra.Command{
		Use:   "init",
		Short: "Set up NOCA and resume safely after interruptions",
		Args:  cobra.NoArgs,
		RunE:  runInit,
	})
}

func runInit(cmd *cobra.Command, _ []string) error {
	if runtime.GOOS != "linux" {
		return errors.New("noca init currently supports Linux and WSL2; native Windows operator setup requires a Windows OpenShell runtime")
	}
	if !term.IsTerminal(int(os.Stdin.Fd())) {
		return errors.New("noca init needs an interactive terminal; use the existing CLI commands for scripted setup")
	}
	state, err := loadInitState()
	if err != nil {
		return err
	}
	reader := bufio.NewReader(cmd.InOrStdin())
	out := cmd.OutOrStdout()
	if _, err := fmt.Fprintln(out, "NOCA setup — completed steps are checked and skipped when you rerun noca init."); err != nil {
		return err
	}

	if err := ensureInitCredentials(cmd.Context(), reader, out); err != nil {
		return fmt.Errorf("credential setup: %w", err)
	}
	if err := ensureInitRouter(cmd.Context(), reader, out, &state); err != nil {
		return fmt.Errorf("model setup: %w", err)
	}
	if err := saveInitState(state); err != nil {
		return err
	}
	if err := runGatewayStart(cmd.Context(), out); err != nil {
		return fmt.Errorf("gateway setup: %w", err)
	}

	target, err := selectInitTarget(cmd.Context(), reader, out, &state)
	if err != nil {
		return err
	}
	serviceStatus, err := newVMManager().ServicesStatus(cmd.Context(), target)
	if err != nil {
		return fmt.Errorf("check target services: %w", err)
	}
	if serviceStatus.State != vm.ServiceStateRunning {
		return fmt.Errorf("target services are %s; run `noca vm services start %s` and rerun noca init", serviceStatus.State, target)
	}
	state.Target = target
	if err := saveInitState(state); err != nil {
		return err
	}

	sandboxName, err := ensureInitSandbox(cmd.Context(), out, state.Sandbox, target)
	if err != nil {
		return err
	}
	state.Sandbox = sandboxName
	if err := saveInitState(state); err != nil {
		return err
	}
	_, err = fmt.Fprintf(out, "\nSetup complete. Run a task with:\n  noca task start %s --task-id first-run --query %q\n", sandboxName, "Inspect the current desktop and describe what is visible.")
	return err
}

func ensureInitCredentials(ctx context.Context, reader *bufio.Reader, out io.Writer) error {
	store := credentials.Default()
	cfg, err := store.Configuration()
	if errors.Is(err, credentials.ErrMissing) {
		backend, err := promptInit(reader, out, "Credential backend (secret-service/systemd)", "secret-service")
		if err != nil {
			return err
		}
		cfg, err = store.Configure(ctx, backend)
	}
	if err != nil {
		return err
	}
	if err := store.Probe(ctx); err != nil {
		_, _ = fmt.Fprintln(out, "Credential check failed. Run `noca credentials doctor` for the exact cause and recovery step.")
		return err
	}
	_, err = fmt.Fprintf(out, "[ok] protected credential store (%s)\n", cfg.Backend)
	return err
}

func ensureInitRouter(ctx context.Context, reader *bufio.Reader, out io.Writer, state *initState) error {
	path := config.RouterConfigPath()
	cfg, err := router.LoadConfig(path)
	if err != nil {
		return err
	}
	if state.Provider == "" {
		state.Provider, err = promptInit(reader, out, "Provider name", "noca-init")
		if err != nil {
			return err
		}
		if err := saveInitState(*state); err != nil {
			return err
		}
	}
	provider, exists := cfg.Providers[state.Provider]
	if !exists {
		if state.ProviderType == "" {
			state.ProviderType, err = promptInit(reader, out, "Provider (nvidia/openai/anthropic/nvcf)", "nvidia")
			if err != nil {
				return err
			}
		}
		state.ProviderType = strings.ToLower(state.ProviderType)
		if state.ProviderType != "nvidia" && state.ProviderType != "nvcf" && state.ProviderType != "openai" && state.ProviderType != "anthropic" {
			return errors.New("provider must be nvidia, nvcf, openai, or anthropic")
		}
		planning, err := promptInit(reader, out, "Planning model ID", "")
		if err != nil {
			return err
		}
		general, err := promptInit(reader, out, "Vision-capable general model ID", planning)
		if err != nil {
			return err
		}
		state.PlanningModel, state.GeneralModel = planning, general
		if err := saveInitState(*state); err != nil {
			return err
		}
		if state.CredentialRef == "" {
			key, err := readInitSecret(out, "Provider API key: ")
			if err != nil {
				return err
			}
			ref, err := credentials.Default().Create(ctx, "provider", state.Provider, key)
			for i := range key {
				key[i] = 0
			}
			if err != nil {
				return err
			}
			state.CredentialRef = ref
			if err := saveInitState(*state); err != nil {
				return err
			}
		}
		providerType := strings.ToLower(state.ProviderType)
		baseURL := router.DefaultBaseURL(providerType)
		if err := cfg.AddProvider(state.Provider, providerType, baseURL, ""); err != nil {
			return err
		}
		provider = cfg.Providers[state.Provider]
		provider.APIKeyRef = state.CredentialRef
		cfg.Providers[state.Provider] = provider
	} else {
		if state.PlanningModel == "" {
			if route, ok := cfg.Routes["noca/planning"]; ok && route.Provider == state.Provider {
				state.PlanningModel = route.Model
			} else {
				state.PlanningModel, err = promptInit(reader, out, "Planning model ID", "")
				if err != nil {
					return err
				}
			}
		}
		if state.GeneralModel == "" {
			if route, ok := cfg.Routes["noca/general"]; ok && route.Provider == state.Provider {
				state.GeneralModel = route.Model
			} else {
				state.GeneralModel, err = promptInit(reader, out, "Vision-capable general model ID", state.PlanningModel)
				if err != nil {
					return err
				}
			}
		}
		if err := saveInitState(*state); err != nil {
			return err
		}
	}
	if provider.Type != "local" {
		if provider.APIKeyEnv != "" && os.Getenv(provider.APIKeyEnv) == "" {
			return fmt.Errorf("provider %q needs environment variable %s; set it in this shell and rerun noca init", state.Provider, provider.APIKeyEnv)
		}
		if provider.APIKeyEnv == "" && provider.APIKeyRef == "" {
			key, err := readInitSecret(out, "Provider API key: ")
			if err != nil {
				return err
			}
			ref, err := credentials.Default().Create(ctx, "provider", state.Provider, key)
			for i := range key {
				key[i] = 0
			}
			if err != nil {
				return err
			}
			state.CredentialRef = ref
			if err := saveInitState(*state); err != nil {
				return err
			}
			provider.APIKeyRef = ref
			cfg.Providers[state.Provider] = provider
		}
	}
	if err := addInitRoute(&cfg, "noca/planning", state.Provider, state.PlanningModel); err != nil {
		return err
	}
	if err := addInitRoute(&cfg, "noca/general", state.Provider, state.GeneralModel); err != nil {
		return err
	}
	if err := router.SaveConfig(path, cfg); err != nil {
		return err
	}
	sup, err := newSupervisor(path)
	if err != nil {
		return err
	}
	if err := sup.EnsureRunning(); err != nil {
		return err
	}
	_, err = fmt.Fprintln(out, "[ok] model routes and router")
	return err
}

func addInitRoute(cfg *router.Config, alias, provider, model string) error {
	if existing, ok := cfg.Routes[alias]; ok {
		if existing.Provider != provider || existing.Model != model {
			return fmt.Errorf("route %q already points to %s/%s; update it explicitly before rerunning init", alias, existing.Provider, existing.Model)
		}
		return nil
	}
	return cfg.AddRoute(alias, provider, model, 600)
}

func selectInitTarget(ctx context.Context, reader *bufio.Reader, out io.Writer, state *initState) (string, error) {
	store := vm.NewStore(config.VMsPath())
	records, err := store.List()
	if err != nil {
		return "", err
	}
	if state.Target != "" {
		if _, err := store.Get(state.Target); err == nil {
			return state.Target, nil
		}
		if state.TargetHost != "" {
			return registerInitTarget(ctx, reader, out, state)
		}
	}
	if len(records) == 0 {
		return registerInitTarget(ctx, reader, out, state)
	}
	_, _ = fmt.Fprintln(out, "Registered targets:")
	for _, record := range records {
		_, _ = fmt.Fprintf(out, "  %s (%s)\n", record.ID, record.ServicePlatform)
	}
	selected, err := promptInit(reader, out, "Target name", records[0].ID)
	if err != nil {
		return "", err
	}
	if _, err := store.Get(selected); err != nil {
		return "", err
	}
	return selected, nil
}

func registerInitTarget(ctx context.Context, reader *bufio.Reader, out io.Writer, state *initState) (string, error) {
	if isWSLInitHost() {
		_, _ = fmt.Fprintln(out, "Use the logged-in Windows desktop as the target. Enable Windows OpenSSH Server first; the target account must own the interactive desktop session.")
	}
	if !isWSLInitHost() {
		choice, err := promptInit(reader, out, "Target (local/ssh)", "local")
		if err != nil {
			return "", err
		}
		if choice == "local" {
			name, err := promptInit(reader, out, "Target name", firstNonEmpty(state.Target, "local"))
			if err != nil {
				return "", err
			}
			state.Target = name
			if err := saveInitState(*state); err != nil {
				return "", err
			}
			record, err := newVMManager().Add(ctx, vm.AddOptions{Kind: vm.KindLocal, DisplayName: name, Progress: func(message string) { _, _ = fmt.Fprintln(out, message) }})
			return record.ID, err
		}
		if choice != "ssh" {
			return "", errors.New("target must be local or ssh")
		}
	}
	hostFallback := ""
	if isWSLInitHost() {
		hostFallback = firstNonEmpty(state.TargetHost, wslHostAddress())
	}
	host, err := promptInit(reader, out, "Target SSH address", firstNonEmpty(state.TargetHost, hostFallback))
	if err != nil {
		return "", err
	}
	name, err := promptInit(reader, out, "Target name", firstNonEmpty(state.Target, "windows-desktop"))
	if err != nil {
		return "", err
	}
	user, err := promptInit(reader, out, "SSH username", state.TargetUser)
	if err != nil {
		return "", err
	}
	portFallback := "22"
	if state.TargetPort > 0 {
		portFallback = strconv.Itoa(state.TargetPort)
	}
	portText, err := promptInit(reader, out, "SSH port", portFallback)
	if err != nil {
		return "", err
	}
	port, err := strconv.Atoi(portText)
	if err != nil || port < 1 || port > 65535 {
		return "", errors.New("SSH port must be between 1 and 65535")
	}
	state.Target, state.TargetHost, state.TargetUser, state.TargetPort = name, host, user, port
	if err := saveInitState(*state); err != nil {
		return "", err
	}
	password, err := readInitSecret(out, "SSH password: ")
	if err != nil {
		return "", err
	}
	passwordText := string(password)
	for i := range password {
		password[i] = 0
	}
	record, err := newVMManager().Add(ctx, vm.AddOptions{
		Kind: vm.KindBYOVM, DisplayName: name, Address: host, Port: port, Username: user, Password: passwordText,
		Progress: func(message string) { _, _ = fmt.Fprintln(out, message) },
	})
	return record.ID, err
}

func isWSLInitHost() bool {
	if os.Getenv("WSL_DISTRO_NAME") != "" {
		return true
	}
	data, err := os.ReadFile("/proc/sys/kernel/osrelease")
	return err == nil && strings.Contains(strings.ToLower(string(data)), "microsoft")
}

func wslHostAddress() string {
	output, err := exec.Command("ip", "route", "show", "default").Output()
	if err != nil {
		return ""
	}
	fields := strings.Fields(string(output))
	for i := 0; i+1 < len(fields); i++ {
		if fields[i] == "via" {
			return fields[i+1]
		}
	}
	return ""
}

func ensureInitSandbox(ctx context.Context, out io.Writer, preferred, target string) (string, error) {
	name := preferred
	if name == "" {
		name = "noca-first-run"
	}
	store := sandbox.NewStore(config.SandboxesPath())
	records, err := store.ListSandboxes()
	if err != nil {
		return "", err
	}
	var record *sandbox.Record
	for i := range records {
		if records[i].ID == name {
			record = &records[i]
			break
		}
	}
	if record == nil {
		pullPolicy, err := sandboxpkg.ParsePullPolicy("")
		if err != nil {
			return "", err
		}
		view, err := createManagedSandbox(ctx, out, sandboxCreateFlags{name: name}, pullPolicy, awsEnvironmentEnabled())
		if err != nil {
			return "", err
		}
		_, _ = fmt.Fprintf(out, "[ok] created sandbox %s\n", view.Record.ID)
	}
	if record != nil && record.LinkedVM == target {
		return name, nil
	}
	if record != nil && record.LinkedVM != "" && record.LinkedVM != target {
		return "", fmt.Errorf("sandbox %q is already linked to target %q; unlink it before changing targets", name, record.LinkedVM)
	}
	if err := runSandboxLink(ctx, out, name, target); err != nil {
		if !strings.Contains(err.Error(), "already linked") {
			return "", err
		}
	}
	return name, nil
}

func promptInit(reader *bufio.Reader, out io.Writer, label, fallback string) (string, error) {
	if fallback != "" {
		_, _ = fmt.Fprintf(out, "%s [%s]: ", label, fallback)
	} else {
		_, _ = fmt.Fprintf(out, "%s: ", label)
	}
	value, err := reader.ReadString('\n')
	if err != nil && !errors.Is(err, io.EOF) {
		return "", err
	}
	value = strings.TrimSpace(value)
	if value == "" {
		value = fallback
	}
	if value == "" {
		return "", fmt.Errorf("%s is required", label)
	}
	return value, nil
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return value
		}
	}
	return ""
}

func readInitSecret(out io.Writer, prompt string) ([]byte, error) {
	_, _ = fmt.Fprint(out, prompt)
	value, err := term.ReadPassword(int(os.Stdin.Fd()))
	_, _ = fmt.Fprintln(out)
	if err != nil {
		return nil, errors.New("could not read API key")
	}
	if len(bytes.TrimSpace(value)) == 0 {
		return nil, errors.New("API key is required")
	}
	return value, nil
}

func initStatePath() string { return filepath.Join(config.Dir(), "init-state.json") }

func loadInitState() (initState, error) {
	data, err := os.ReadFile(initStatePath())
	if errors.Is(err, os.ErrNotExist) {
		return initState{Version: initStateVersion}, nil
	}
	if err != nil {
		return initState{}, err
	}
	var state initState
	if err := json.Unmarshal(data, &state); err != nil || state.Version != initStateVersion {
		return initState{}, errors.New("setup state is invalid; move ~/.noca/init-state.json aside and rerun noca init")
	}
	return state, nil
}

func saveInitState(state initState) error {
	if err := os.MkdirAll(config.Dir(), 0o700); err != nil {
		return err
	}
	data, err := json.MarshalIndent(state, "", "  ")
	if err != nil {
		return err
	}
	path := initStatePath()
	temp := path + ".tmp"
	if err := os.WriteFile(temp, append(data, '\n'), 0o600); err != nil {
		return err
	}
	if err := os.Chmod(temp, 0o600); err != nil {
		_ = os.Remove(temp)
		return err
	}
	return os.Rename(temp, path)
}
