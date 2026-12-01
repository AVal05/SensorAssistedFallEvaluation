# Host build of the exact firmware sources (same files go into the MCU project).
CC ?= cc
CFLAGS ?= -O2 -std=c99 -Wall -Wextra -Wno-misleading-indentation -ffp-contract=off
SRC = src/fd_features.c src/fd_detector.c generated/fd_model.c host/fd_host.c
fd_host: $(SRC)
	$(CC) $(CFLAGS) -Isrc -Igenerated $(SRC) -lm -o $@
size: $(SRC)
	$(CC) -Os -std=c99 -c -Isrc -Igenerated generated/fd_model.c -o /tmp/fd_model.o && size /tmp/fd_model.o
clean:
	rm -f fd_host
