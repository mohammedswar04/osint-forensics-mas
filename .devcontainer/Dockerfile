FROM mcr.microsoft.com/devcontainers/python:1-3.13-bookworm

# The base image ships a Yarn apt source whose signing key has expired, which makes every
# `apt-get update` fail (and with it the sshd feature and our setup). This project does not
# use Yarn, so the source is removed before anything else runs.
RUN rm -f /etc/apt/sources.list.d/yarn.list
