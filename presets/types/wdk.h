/* Windows Driver Kit (WDK) x64 core kernel structures for fast-decomp. */

typedef int32_t NTSTATUS;
typedef uint16_t USHORT;
typedef int16_t CSHORT;
typedef uint8_t UCHAR;
typedef uint8_t KIRQL;
typedef int8_t KPROCESSOR_MODE;
typedef uint64_t ULONG_PTR;
typedef int64_t LONG_PTR;
typedef void *PVOID;
typedef void *HANDLE;
typedef WCHAR *PWSTR;

struct DEVICE_OBJECT;
struct DRIVER_OBJECT;
struct IRP;
struct IO_STACK_LOCATION;

typedef struct LIST_ENTRY {
    struct LIST_ENTRY *Flink;
    struct LIST_ENTRY *Blink;
} LIST_ENTRY;

typedef struct UNICODE_STRING {
    USHORT Length;
    USHORT MaximumLength;
    PWSTR Buffer;
} UNICODE_STRING;

typedef struct OBJECT_ATTRIBUTES {
    ULONG Length;
    HANDLE RootDirectory;
    UNICODE_STRING *ObjectName;
    ULONG Attributes;
    PVOID SecurityDescriptor;
    PVOID SecurityQualityOfService;
} OBJECT_ATTRIBUTES;

typedef struct IO_STATUS_BLOCK {
    union {
        NTSTATUS Status;
        PVOID Pointer;
    };
    ULONG_PTR Information;
} IO_STATUS_BLOCK;

typedef struct IO_STACK_LOCATION @size(0x48) {
    UCHAR MajorFunction @ 0x00;
    UCHAR MinorFunction @ 0x01;
    UCHAR Flags @ 0x02;
    UCHAR Control @ 0x03;
    union {
        struct {
            ULONG OutputBufferLength @ 0x00;
            ULONG InputBufferLength @ 0x08;
            ULONG IoControlCode @ 0x10;
            PVOID Type3InputBuffer @ 0x18;
        } DeviceIoControl;
        struct {
            ULONG Length @ 0x00;
            ULONG Key @ 0x08;
            int64_t ByteOffset @ 0x10;
        } Read;
        struct {
            ULONG Length @ 0x00;
            ULONG Key @ 0x08;
            int64_t ByteOffset @ 0x10;
        } Write;
        struct {
            PVOID Argument1 @ 0x00;
            PVOID Argument2 @ 0x08;
            PVOID Argument3 @ 0x10;
            PVOID Argument4 @ 0x18;
        } Others;
    } Parameters @ 0x08;
    struct DEVICE_OBJECT *DeviceObject @ 0x28;
    PVOID FileObject @ 0x30;
    PVOID CompletionRoutine @ 0x38;
    PVOID Context @ 0x40;
} IO_STACK_LOCATION;

typedef struct IRP @size(0xd0) {
    CSHORT Type @ 0x00;
    USHORT Size @ 0x02;
    PVOID MdlAddress @ 0x08;
    ULONG Flags @ 0x10;
    PVOID SystemBuffer @ 0x18;
    LIST_ENTRY ThreadListEntry @ 0x20;
    IO_STATUS_BLOCK IoStatus @ 0x30;
    KPROCESSOR_MODE RequestorMode @ 0x40;
    BOOLEAN PendingReturned @ 0x41;
    int8_t StackCount @ 0x42;
    int8_t CurrentLocation @ 0x43;
    BOOLEAN Cancel @ 0x44;
    KIRQL CancelIrql @ 0x45;
    PVOID UserIosb @ 0x48;
    PVOID UserEvent @ 0x50;
    PVOID CancelRoutine @ 0x68;
    PVOID UserBuffer @ 0x70;
    struct IO_STACK_LOCATION *CurrentStackLocation @ 0xb8;
    PVOID OriginalFileObject @ 0xc0;
} IRP;

typedef struct DEVICE_OBJECT @size(0x150) {
    CSHORT Type @ 0x00;
    USHORT Size @ 0x02;
    LONG ReferenceCount @ 0x04;
    struct DRIVER_OBJECT *DriverObject @ 0x08;
    struct DEVICE_OBJECT *NextDevice @ 0x10;
    struct DEVICE_OBJECT *AttachedDevice @ 0x18;
    struct IRP *CurrentIrp @ 0x20;
    PVOID Timer @ 0x28;
    ULONG Flags @ 0x30;
    ULONG Characteristics @ 0x34;
    PVOID Vpb @ 0x38;
    PVOID DeviceExtension @ 0x40;
    ULONG DeviceType @ 0x48;
    int8_t StackSize @ 0x4c;
    ULONG AlignmentRequirement @ 0x98;
    PVOID DeviceObjectExtension @ 0x108;
} DEVICE_OBJECT;

typedef struct DRIVER_OBJECT @size(0x150) {
    CSHORT Type @ 0x00;
    CSHORT Size @ 0x02;
    struct DEVICE_OBJECT *DeviceObject @ 0x08;
    ULONG Flags @ 0x10;
    PVOID DriverStart @ 0x18;
    ULONG DriverSize @ 0x20;
    PVOID DriverSection @ 0x28;
    PVOID DriverExtension @ 0x30;
    UNICODE_STRING DriverName @ 0x38;
    UNICODE_STRING *HardwareDatabase @ 0x48;
    PVOID FastIoDispatch @ 0x50;
    PVOID DriverInit @ 0x58;
    PVOID DriverStartIo @ 0x60;
    PVOID DriverUnload @ 0x68;
    PVOID MajorFunction[28] @ 0x70;
} DRIVER_OBJECT;
