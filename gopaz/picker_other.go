//go:build !windows && !(linux && desktop && cgo)

package main

import "errors"

func pickVideoFile() (string, error) {
	return "", errors.New("native file picker is only available on Windows")
}

func pickOutputFolder() (string, error) {
	return "", errors.New("native folder picker is only available on Windows")
}

// pickPresetFile returns an error; the Web UI imports preset files itself.
func pickPresetFile() (string, error) {
	return "", errors.New("native file dialogs are not available in this build")
}

// pickPresetSave returns an error; the Web UI downloads preset files itself.
func pickPresetSave(string) (string, error) {
	return "", errors.New("native file dialogs are not available in this build")
}

// nativeDialogsAvailable reports whether native open and save dialogs exist.
func nativeDialogsAvailable() bool { return false }
