// SPDX-License-Identifier: LGPL-3.0-or-later
// Entry point of the bine AppImage: a static program that removes the host's library injection
// from the environment, then runs the real wrapper (TARGET).
//
// Steam starts programs with LD_PRELOAD=.../gameoverlayrenderer.so. Loaded into the AppImage's own
// glibc, the overlay cannot find its libGL.so.1 and the wrapper's first dynamic program exits at
// once. Being static, this program is not affected. LD_LIBRARY_PATH, GTK_PATH and the like name host
// libraries that are just as incompatible with the bundled closure.
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char** argv) {
    (void)argc;
    static const char* const host_only[] = {
        "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT", "GTK_PATH", "GTK_MODULES", "GTK_EXE_PREFIX",
        "GIO_EXTRA_MODULES", "GDK_PIXBUF_MODULEDIR", "PYTHONHOME", "PYTHONPATH",
    };
    for (size_t i = 0; i < sizeof host_only / sizeof host_only[0]; ++i) {
        unsetenv(host_only[i]);
    }
    argv[0] = (char*)TARGET;
    execv(TARGET, argv);
    perror("bine: " TARGET);
    return 127;
}
