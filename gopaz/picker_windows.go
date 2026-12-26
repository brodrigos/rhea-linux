//go:build windows

package main

import (
	"errors"
	"runtime"
	"sync"

	winfilepicker "gopaz/winfilepicker"
)

var pickerMu sync.Mutex

func pickVideoFile() (string, error) {
	pickerMu.Lock()
	defer pickerMu.Unlock()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return winfilepicker.SelectFile("Select Video", videoExtensions)
}

func pickOutputFolder() (string, error) {
	pickerMu.Lock()
	defer pickerMu.Unlock()
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	return winfilepicker.SelectFolder("Select Output Folder")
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
