package main

import (
	"flag"
	"testing"
)

func TestGlobalFlagAction(t *testing.T) {
	cases := []struct {
		args []string
		want string
	}{
		{[]string{"-h"}, "help"},
		{[]string{"--help"}, "help"},
		{[]string{"upscale", "-i", "a.mp4", "--help"}, "help"},
		{[]string{"interpolate", "-h"}, "help"},
		{[]string{"-v"}, "version"},
		{[]string{"--version"}, "version"},
		{[]string{"-V"}, "version"},
		{[]string{"serve", "--port", "8765", "-v"}, "version"},
		{[]string{"upscale", "-i", "a.mp4"}, ""},
		{[]string{}, ""},
	}
	for _, c := range cases {
		if got := globalFlagAction(c.args); got != c.want {
			t.Errorf("globalFlagAction(%v) = %q, want %q", c.args, got, c.want)
		}
	}
}

func TestVersionFormat(t *testing.T) {
	if version == "" || version[0] != 'v' {
		t.Fatalf("version = %q, want v-prefixed", version)
	}
}

func TestEnhanceFlagsRecoverOriginalDetail(t *testing.T) {
	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	ef := addEnhanceFlags(fs)
	if err := fs.Parse([]string{"--recover-original-detail", "20"}); err != nil {
		t.Fatal(err)
	}
	if err := ef.validate(); err != nil {
		t.Fatalf("valid value rejected: %v", err)
	}
	rhea, err := GetModel("rhea")
	if err != nil {
		t.Fatal(err)
	}
	if got := ef.params(rhea)[RecoverOriginalDetailKey]; got != 20 {
		t.Fatalf("rhea params[%s] = %v, want 20", RecoverOriginalDetailKey, got)
	}
	proteus, err := GetModel("proteus")
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := ef.params(proteus)[RecoverOriginalDetailKey]; ok {
		t.Fatalf("proteus must not receive %s", RecoverOriginalDetailKey)
	}
	for _, bad := range []string{"-1", "101"} {
		fs := flag.NewFlagSet("test", flag.ContinueOnError)
		ef := addEnhanceFlags(fs)
		if err := fs.Parse([]string{"--recover-original-detail", bad}); err != nil {
			t.Fatal(err)
		}
		if err := ef.validate(); err == nil {
			t.Fatalf("%s accepted", bad)
		}
	}
}
