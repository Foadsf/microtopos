/* Contents/MacOS/microtopos: starts the Python inside the bundle and runs MicroTopos in this same process, so macOS
 * attributes the window, the menu bar and the camera permission to microtopos.app.
 *
 * libpython is opened by path, not linked: its recorded install name is the build machine's. RTLD_GLOBAL because the
 * extension modules look its symbols up in the global namespace. */
#include <Python.h>
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LOAD(name)                                                  \
    __typeof__(&name) p_##name = (__typeof__(&name))dlsym(lib, #name); \
    if (!p_##name) return fail(#name, dlerror())

static int fail(const char *what, const char *why) {
    fprintf(stderr, "microtopos: cannot start the bundled Python: %s: %s\n", what, why ? why : "unknown error");
    return 1;
}

int main(int argc, char **argv) {
    char raw[PATH_MAX], exe[PATH_MAX], home[PATH_MAX + 32], libpath[PATH_MAX + 64];
    uint32_t size = sizeof raw;
    if (_NSGetExecutablePath(raw, &size) != 0 || !realpath(raw, exe)) return fail("locating the program", NULL);
    snprintf(home, sizeof home, "%s", exe);
    for (int i = 0; i < 2; i++) { /* .../Contents/MacOS/microtopos -> .../Contents */
        char *slash = strrchr(home, '/');
        if (!slash) return fail("locating the bundle", exe);
        *slash = '\0';
    }
    strncat(home, "/Resources/python", sizeof home - strlen(home) - 1);
    snprintf(libpath, sizeof libpath, "%s/lib/libpython3.12.dylib", home);

    void *lib = dlopen(libpath, RTLD_NOW | RTLD_GLOBAL);
    if (!lib) return fail(libpath, dlerror());
    LOAD(PyPreConfig_InitIsolatedConfig);
    LOAD(Py_PreInitialize);
    LOAD(PyConfig_InitIsolatedConfig);
    LOAD(PyConfig_SetBytesString);
    LOAD(PyConfig_SetBytesArgv);
    LOAD(Py_InitializeFromConfig);
    LOAD(Py_ExitStatusException);
    LOAD(PyStatus_Exception);
    LOAD(Py_RunMain);

    /* isolated: PYTHON* variables and the user's site-packages must not reach into the bundle */
    PyPreConfig pre;
    p_PyPreConfig_InitIsolatedConfig(&pre);
    pre.utf8_mode = 1; /* an app opened from Finder has no locale set */
    PyStatus status = p_Py_PreInitialize(&pre);
    if (p_PyStatus_Exception(status)) p_Py_ExitStatusException(status);

    PyConfig config;
    p_PyConfig_InitIsolatedConfig(&config);
    config.parse_argv = 0;             /* every argument is MicroTopos's, not the interpreter's */
    config.write_bytecode = 0;         /* a new file inside the bundle would break its signature */
    config.install_signal_handlers = 1; /* Ctrl-C in a terminal */
#define CHECK(call)                                                     \
    do {                                                                \
        status = (call);                                                \
        if (p_PyStatus_Exception(status)) p_Py_ExitStatusException(status); \
    } while (0)
    CHECK(p_PyConfig_SetBytesString(&config, &config.home, home));
    CHECK(p_PyConfig_SetBytesString(&config, &config.executable, exe));
    CHECK(p_PyConfig_SetBytesString(&config, &config.run_command, "from microtopos.app import main; main()"));
    CHECK(p_PyConfig_SetBytesArgv(&config, argc, argv));
    CHECK(p_Py_InitializeFromConfig(&config));
    return p_Py_RunMain();
}
