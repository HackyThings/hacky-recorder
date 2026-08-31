# Fetch and build sph2pipe, the NIST SPHERE decoder the ICSI corpus audio needs
# (the per-channel files are shorten-compressed SPH, which nothing else reads).
#
# Upstream is POSIX C; three small shims let MSVC compile it unchanged. Builds into
# <data>\tools\sph2pipe\sph2pipe.exe, which is where icsi.py expects it.

param(
    [string]$DataDir = $(if ($env:HACKY_TONE_DATA) { $env:HACKY_TONE_DATA } else { $PSScriptRoot })
)

$ErrorActionPreference = "Stop"
$dir = Join-Path $DataDir "tools\sph2pipe"

if (-not (Test-Path (Join-Path $dir "sph2pipe.c"))) {
    git clone --depth 1 https://github.com/burrmill/sph2pipe $dir
}

Set-Content -Encoding ascii (Join-Path $dir "unistd.h") @'
#include <io.h>
#include <fcntl.h>
#include <process.h>
#include <string.h>
#define index strchr
extern char *optarg;
extern int optind;
int getopt(int argc, char * const argv[], const char *optstring);
'@

Set-Content -Encoding ascii (Join-Path $dir "strings.h") @'
#include <string.h>
#define strcasecmp _stricmp
#define strncasecmp _strnicmp
'@

Set-Content -Encoding ascii (Join-Path $dir "getopt.c") @'
/* minimal getopt so sph2pipe links under MSVC */
#include <stdio.h>
#include <string.h>
char *optarg = 0;
int optind = 1;
static int optpos = 1;
int getopt(int argc, char * const argv[], const char *optstring)
{
    const char *arg, *opt;
    optarg = 0;
    if (optind >= argc) return -1;
    arg = argv[optind];
    if (arg[0] != '-' || arg[1] == '\0') return -1;
    if (strcmp(arg, "--") == 0) { optind++; return -1; }
    opt = strchr(optstring, arg[optpos]);
    if (opt == 0) {
        fprintf(stderr, "unknown option -%c\n", arg[optpos]);
        optind++; optpos = 1;
        return '?';
    }
    if (opt[1] == ':') {
        if (arg[optpos + 1] != '\0') {
            optarg = (char *)&arg[optpos + 1];
            optind++;
        } else {
            if (optind + 1 >= argc) {
                fprintf(stderr, "option -%c needs an argument\n", *opt);
                optind++; optpos = 1;
                return '?';
            }
            optarg = argv[optind + 1];
            optind += 2;
        }
        optpos = 1;
    } else {
        if (arg[optpos + 1] != '\0') optpos++;
        else { optind++; optpos = 1; }
    }
    return *opt;
}
'@

function Find-VsDevCmd {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $root = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($root) {
            $candidate = Join-Path $root "Common7\Tools\VsDevCmd.bat"
            if (Test-Path $candidate) { return $candidate }
        }
    }
    foreach ($edition in @("BuildTools", "Community", "Professional", "Enterprise")) {
        $candidate = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\$edition\Common7\Tools\VsDevCmd.bat"
        if (Test-Path $candidate) { return $candidate }
    }
    throw "VsDevCmd.bat not found - install the VS Build Tools"
}

$vsdev = Find-VsDevCmd
cmd /c "`"$vsdev`" -arch=x64 -no_logo && cd /d `"$dir`" && cl /nologo /O2 /I. /D_CRT_SECURE_NO_WARNINGS sph2pipe.c shorten_x.c file_headers.c getopt.c /Fe:sph2pipe.exe"
if (-not (Test-Path (Join-Path $dir "sph2pipe.exe"))) { throw "sph2pipe build failed" }
Write-Host "built $dir\sph2pipe.exe"
