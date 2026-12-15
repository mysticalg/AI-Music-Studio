#ifndef SourceRoot
 #error Specify the verified release staging directory with /DSourceRoot
#endif
#ifndef OutputRoot
 #error Specify the destination directory with /DOutputRoot
#endif
#define StudioVersion GetStringFileInfo(AddBackslash(SourceRoot) + "Mutagen.exe", "ProductVersion")
#ifndef MyAppVersion
  #define MyAppVersion "v" + StudioVersion
#endif
[Setup]
AppId={{588DDC59-30F9-4853-9C14-D772310BA5FD}
AppName=Mutagen Music Studio
AppVersion={#StudioVersion}
VersionInfoVersion={#StudioVersion}.0
VersionInfoProductVersion={#StudioVersion}.0
VersionInfoTextVersion={#StudioVersion}
VersionInfoProductTextVersion={#StudioVersion}
DefaultDirName={localappdata}\Programs\Mutagen Music Studio
DefaultGroupName=Mutagen Music Studio
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputRoot}
OutputBaseFilename=Mutagen-{#MyAppVersion}-setup
Compression=lzma2/fast
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\Mutagen.exe
AllowNoIcons=yes
CreateUninstallRegKey=RegisterInstall
Uninstallable=RegisterInstall
UsePreviousAppDir=no
UsePreviousGroup=no
CloseApplications=no
RestartApplications=no
[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked
[Files]
Source: "{#SourceRoot}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\Mutagen Music Studio"; Filename: "{app}\Mutagen.exe"; WorkingDir: "{app}"; Check: RegisterInstall
Name: "{group}\Demo Songs"; Filename: "{app}\Demos"; Check: RegisterInstall
Name: "{autodesktop}\Mutagen Music Studio"; Filename: "{app}\Mutagen.exe"; WorkingDir: "{app}"; Tasks: desktopicon; Check: RegisterInstall
[Code]
function RegisterInstall: Boolean;
begin
  Result := ExpandConstant('{param:CHECK|0}') <> '1';
end;
