//go:build linux && desktop && cgo

package main

/*
#cgo pkg-config: gtk+-3.0 webkit2gtk-4.1
#include <stdio.h>
#include <stdlib.h>
#include <gtk/gtk.h>
#include <gdk/gdkkeysyms.h>
#include <webkit2/webkit2.h>

static GtkWidget *gopaz_window = NULL;

static void gopaz_on_destroy(GtkWidget *widget, gpointer data) {
	(void)widget;
	(void)data;
	gtk_main_quit();
}

static gboolean gopaz_on_key(GtkWidget *widget, GdkEventKey *event, gpointer data) {
	(void)data;
	guint state = event->state & gtk_accelerator_get_default_mod_mask();
	if (state == GDK_CONTROL_MASK &&
	    (event->keyval == GDK_KEY_q || event->keyval == GDK_KEY_Q ||
	     event->keyval == GDK_KEY_w || event->keyval == GDK_KEY_W)) {
		gtk_widget_destroy(widget);
		return TRUE;
	}
	if (event->keyval == GDK_KEY_F11) {
		GdkWindow *win = gtk_widget_get_window(widget);
		if (win && (gdk_window_get_state(win) & GDK_WINDOW_STATE_FULLSCREEN)) {
			gtk_window_unfullscreen(GTK_WINDOW(widget));
		} else {
			gtk_window_fullscreen(GTK_WINDOW(widget));
		}
		return TRUE;
	}
	return FALSE;
}

static gboolean gopaz_close_idle(gpointer data) {
	(void)data;
	if (gopaz_window != NULL) {
		gtk_widget_destroy(gopaz_window);
	} else {
		gtk_main_quit();
	}
	return G_SOURCE_REMOVE;
}

void gopaz_close_window(void) {
	g_idle_add(gopaz_close_idle, NULL);
}

int gopaz_run_window(const char *url, const char *icon_path) {
	int argc = 1;
	char *argv[] = {"gopaz", NULL};
	char **argvp = argv;
	if (!gtk_init_check(&argc, &argvp)) {
		return 1;
	}
	gopaz_window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
	gtk_window_set_title(GTK_WINDOW(gopaz_window), "Gopaz");
	gtk_window_set_default_size(GTK_WINDOW(gopaz_window), 1360, 900);
	gtk_window_set_icon_name(GTK_WINDOW(gopaz_window), "gopaz");
	if (icon_path && icon_path[0]) {
		gtk_window_set_icon_from_file(GTK_WINDOW(gopaz_window), icon_path, NULL);
	}
	g_signal_connect(gopaz_window, "destroy", G_CALLBACK(gopaz_on_destroy), NULL);
	g_signal_connect(gopaz_window, "key-press-event", G_CALLBACK(gopaz_on_key), NULL);

	WebKitSettings *settings = webkit_settings_new();
	webkit_settings_set_media_playback_requires_user_gesture(settings, FALSE);
	webkit_settings_set_enable_developer_extras(settings, FALSE);
	if (g_getenv("GOPAZ_DEBUG") != NULL) {
		webkit_settings_set_enable_write_console_messages_to_stdout(settings, TRUE);
	}
	// Allow both compare videos to play without a fresh user gesture: WebKitGTK
	// pauses or rejects the original video after a preview without this.
	WebKitWebsitePolicies *policies = webkit_website_policies_new_with_policies(
		"autoplay", WEBKIT_AUTOPLAY_ALLOW, NULL);
	GtkWidget *view = GTK_WIDGET(g_object_new(WEBKIT_TYPE_WEB_VIEW,
		"settings", settings, "website-policies", policies, NULL));
	g_object_unref(settings);
	g_object_unref(policies);
	gtk_container_add(GTK_CONTAINER(gopaz_window), view);
	webkit_web_view_load_uri(WEBKIT_WEB_VIEW(view), url);
	gtk_widget_show_all(gopaz_window);
	gtk_main();
	gopaz_window = NULL;
	return 0;
}

typedef struct {
	int folder;
	int done;
	char *path;
	GtkWidget *parent;
} GopazPick;

static gboolean gopaz_pick_idle(gpointer data) {
	GopazPick *req = (GopazPick *)data;
	const char *title = req->folder ? "Select output folder" : "Select video";
	GtkFileChooserAction action = req->folder ? GTK_FILE_CHOOSER_ACTION_SELECT_FOLDER
	                                          : GTK_FILE_CHOOSER_ACTION_OPEN;
	GtkWidget *dlg = gtk_file_chooser_dialog_new(title, GTK_WINDOW(req->parent), action,
	                                             "_Cancel", GTK_RESPONSE_CANCEL,
	                                             req->folder ? "_Select" : "_Open", GTK_RESPONSE_ACCEPT,
	                                             NULL);
	if (!req->folder) {
		GtkFileFilter *videos = gtk_file_filter_new();
		gtk_file_filter_set_name(videos, "Video files");
		static const char *patterns[] = {
			"*.mp4", "*.mkv", "*.mov", "*.avi", "*.webm", "*.m4v", "*.ts", "*.m2ts",
			"*.mts", "*.mxf", "*.wmv", "*.flv", "*.mpg", "*.mpeg", "*.3gp", "*.ogv", NULL};
		for (int i = 0; patterns[i]; i++) {
			gtk_file_filter_add_pattern(videos, patterns[i]);
		}
		gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(dlg), videos);
		GtkFileFilter *all = gtk_file_filter_new();
		gtk_file_filter_set_name(all, "All files");
		gtk_file_filter_add_pattern(all, "*");
		gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(dlg), all);
	}
	if (gtk_dialog_run(GTK_DIALOG(dlg)) == GTK_RESPONSE_ACCEPT) {
		req->path = gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(dlg));
	}
	gtk_widget_destroy(dlg);
	g_atomic_int_set(&req->done, 1);
	return G_SOURCE_REMOVE;
}

int gopaz_pick_file(int folder, char *out, int outlen) {
	GopazPick req;
	req.folder = folder;
	req.done = 0;
	req.path = NULL;
	req.parent = gopaz_window;
	g_idle_add(gopaz_pick_idle, &req);
	while (!g_atomic_int_get(&req.done)) {
		g_usleep(5000);
	}
	if (req.path == NULL) {
		return 0;
	}
	if (out && outlen > 0) {
		snprintf(out, (size_t)outlen, "%s", req.path);
	}
	g_free(req.path);
	return 1;
}
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"unsafe"
)

// desktopWindowActive reports whether the GTK main loop is running. The file
// picker is dispatched on that loop, so it cannot work without the window.
var desktopWindowActive atomic.Bool

// desktopUIAvailable reports whether this build opens a native window.
func desktopUIAvailable() bool { return true }

// showDesktopWindow runs the GTK main loop with an embedded WebKit view and
// returns when the window is closed.
func showDesktopWindow(url string) error {
	curl := C.CString(url)
	defer C.free(unsafe.Pointer(curl))
	cicon := C.CString(findDesktopIcon())
	defer C.free(unsafe.Pointer(cicon))
	desktopWindowActive.Store(true)
	defer desktopWindowActive.Store(false)
	if rc := C.gopaz_run_window(curl, cicon); rc != 0 {
		return fmt.Errorf("could not open the desktop window: no graphical display available")
	}
	return nil
}

// findDesktopIcon locates the window icon next to the executable or via GOPAZ_ICON.
func findDesktopIcon() string {
	if p := strings.TrimSpace(os.Getenv("GOPAZ_ICON")); p != "" {
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	dir := filepath.Dir(exe)
	for _, rel := range []string{
		filepath.Join("..", "share", "icons", "hicolor", "256x256", "apps", "gopaz.png"),
		filepath.Join("..", "share", "icons", "gopaz.png"),
		filepath.Join("..", "share", "pixmaps", "gopaz.png"),
		"gopaz.png",
	} {
		p := filepath.Clean(filepath.Join(dir, rel))
		if st, err := os.Stat(p); err == nil && !st.IsDir() {
			return p
		}
	}
	return ""
}

// closeDesktopWindow asks the GTK main loop to close the window.
func closeDesktopWindow() {
	C.gopaz_close_window()
}

func pickVideoFile() (string, error)    { return pickDesktopPath(false) }
func pickOutputFolder() (string, error) { return pickDesktopPath(true) }

// pickDesktopPath opens a native GTK file chooser on the main loop thread.
func pickDesktopPath(folder bool) (string, error) {
	if !desktopWindowActive.Load() {
		return "", errors.New("file picker is only available in the desktop window; enter the path manually")
	}
	buf := (*C.char)(C.malloc(4096))
	if buf == nil {
		return "", errors.New("out of memory")
	}
	defer C.free(unsafe.Pointer(buf))
	flag := C.int(0)
	if folder {
		flag = 1
	}
	if C.gopaz_pick_file(flag, buf, 4096) == 0 {
		return "", errors.New("cancelled")
	}
	return C.GoString(buf), nil
}
